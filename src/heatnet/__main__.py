import sys

from heatnet.cli import main

# The guard matters: worker processes (spawn) re-import this module.
if __name__ == "__main__":
    sys.exit(main())
