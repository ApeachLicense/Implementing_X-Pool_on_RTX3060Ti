"""Compare CLIP loss with larger batches on the fixed 32,000-pair internal pilot."""
from datasets.fourth_pilot import RANDOM
from fourth_pilot import main


BATCH_SIZES = {'b48': 48, 'b64': 64}
ARMS = {arm: (RANDOM, 'clip') for arm in BATCH_SIZES}


if __name__ == '__main__':
    main(arms=ARMS, prefix='batch_pilot', description=__doc__, batch_sizes=BATCH_SIZES)
