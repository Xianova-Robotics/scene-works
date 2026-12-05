from pathlib import Path

SCENES = Path(__file__).resolve().parents[3]/'outputs/ep21-tray-transfer'


def output_directory(argv):
    if '--output-dir' in argv:
        return Path(argv[argv.index('--output-dir')+1]).resolve()
    # Retain the precedence used by the original preview and packaging commands.
    for variant in ('hamer-wrists', 'hamer', 'anatomy', 'joint', 'posture', 'height', 'gait'):
        if '--'+variant in argv:
            return SCENES/('human-'+variant)
    return SCENES/'human'
