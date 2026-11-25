"""Ground-truth emotion lookup using RAF-DB's original 1-based labels."""
from pathlib import PurePosixPath
import re

# RAF-DB partition IDs differ from the classifier's zero-based output order.
RAF_EMOTIONS = {
    1: 'Surprise', 2: 'Fear', 3: 'Disgust', 4: 'Happy',
    5: 'Sad', 6: 'Angry', 7: 'Neutral',
}


def image_key(image):
    """Match source paths and common aligned/resized exports to partition names."""
    name = PurePosixPath(str(image).replace('\\', '/')).name.casefold()
    stem = PurePosixPath(name).stem
    stem = re.sub(r'(?:_aligned|_112|_224)+$', '', stem)
    return stem


def load_raf_labels(path):
    labels = {}
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError('{}:{}: expected an image filename and RAF-DB label 1-7'.format(path, number))
        try:
            class_id = int(fields[1])
            emotion = RAF_EMOTIONS[class_id]
        except (ValueError, KeyError):
            raise ValueError('{}:{}: invalid original RAF-DB label {!r}; expected 1-7'.format(path, number, fields[1])) from None
        key = image_key(fields[0])
        value = (class_id, emotion)
        if key in labels and labels[key] != value:
            raise ValueError('{}:{}: conflicting labels for {}'.format(path, number, fields[0]))
        labels[key] = value
    if not labels:
        raise ValueError('RAF-DB label file is empty: {}'.format(path))
    return labels
