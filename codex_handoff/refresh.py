"""Refresh local continuation artifacts without changing Git or model assets."""
import difflib
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / 'codex_handoff'


def git(*arguments):
    return subprocess.check_output(['git', *arguments], cwd=str(ROOT)).decode('utf-8')


def main():
    files = []
    for path in sorted((ROOT / 'feature_visualization').iterdir()):
        if path.is_file() and path.suffix in ('.py', '.md', '.json'):
            if path.name.endswith('.local.json') and path.name != 'paths.local.json':
                continue
            files.append((path, path.relative_to(ROOT).as_posix()))
    tests = set((ROOT / 'tests').glob('test_feature_visualization*.py'))
    tests.update((ROOT / 'tests').glob('test_viz_features_apvit.py'))
    files.extend((path, path.relative_to(ROOT).as_posix()) for path in sorted(tests))
    for name in ('README.md', '.gitignore', 'CODEX_HANDOFF.md', 'codex_handoff/refresh.py',
                 'figures/checkpoint_comparison/comparison.json', 'figures/checkpoint_comparison/comparison.csv'):
        if (ROOT / name).is_file():
            files.append((ROOT / name, name))
    for name in ('train.py', 'args_for_build_mdl.json'):
        path = ROOT.parent / 'APViT' / name
        if path.is_file():
            files.append((path, 'external/APViT/' + name))
    labels = ROOT.parent.parent / 'Data' / 'RAF-DB' / 'list_patition_label.txt'
    if labels.is_file():
        files.append((labels, 'external/Data/RAF-DB/list_patition_label.txt'))

    tracked = set(git('ls-files').splitlines())
    change_paths = []
    patch = ''
    for path, name in files:
        if not (name.startswith('feature_visualization/') or name.startswith('tests/')):
            continue
        if name.endswith('.local.json'):
            continue
        old = git('show', 'HEAD:' + name) if name in tracked else ''
        new = path.read_text(encoding='utf-8')
        if old == new:
            continue
        change_paths.append(name)
        patch += 'diff --git a/{0} b/{0}\n'.format(name)
        if name not in tracked:
            patch += 'new file mode 100644\n'
        patch += ''.join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                            fromfile='a/' + name if name in tracked else '/dev/null', tofile='b/' + name))
    patch_path = DESTINATION / 'working_changes.patch'
    patch_path.write_bytes(patch.encode('utf-8'))
    snapshot = DESTINATION / 'source_snapshot.zip'
    with zipfile.ZipFile(snapshot, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in files:
            archive.write(path, name)
    manifest = dict(environment_date='2026-11-25', repository=str(ROOT),
                    git_head=git('rev-parse', 'HEAD').strip(), branch=git('branch', '--show-current').strip(),
                    python=sys.version, python_executable=sys.executable,
                    packages={name: importlib.metadata.version(name) for name in
                              ('torch', 'torchvision', 'mmcv', 'numpy', 'matplotlib', 'Pillow')},
                    code_change_paths=change_paths,
                    tracked_worktree_status=git('status', '--short', '-uno').splitlines(),
                    sources=[dict(archive_path=name, bytes=path.stat().st_size,
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path, name in files],
                    artifacts={path.name: dict(bytes=path.stat().st_size,
                                              sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                               for path in (snapshot, patch_path)},
                    exclusions=['Credentials and raw chat archive', 'Checkpoint binaries',
                                'Dataset images and per-image maps', 'Virtual environment', 'Unrelated source files'])
    (DESTINATION / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    with zipfile.ZipFile(snapshot) as archive:
        assert archive.testzip() is None
        for item in manifest['sources']:
            assert hashlib.sha256(archive.read(item['archive_path'])).hexdigest() == item['sha256']
    print('Refreshed and verified {} source files; {} changed code files in patch.'.format(len(files), len(change_paths)))


if __name__ == '__main__':
    main()
