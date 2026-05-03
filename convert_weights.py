"""Compatibility wrapper.

AE.py now exports ae_weights.h directly from ae_model.pth. This script is kept
so old runbooks fail gently instead of looking for the removed ae_weights.json.
"""

from pathlib import Path


def convert():
    header = Path('ae_weights.h')
    if header.exists():
        print('convert_weights.py is no longer needed; AE.py already generated ae_weights.h.')
        print('Current ae_weights.h left unchanged.')
        return

    print('ae_weights.h is missing. Run: python AE.py')


if __name__ == '__main__':
    convert()
