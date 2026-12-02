"""Run the matched CLIP and Debiased Contrastive Learning pilot."""
from datasets.fourth_pilot import RANDOM
from fourth_pilot import main


ARMS = {'clip': (RANDOM, 'clip'), 'dcl': (RANDOM, 'dcl')}


if __name__ == '__main__':
    main(arms=ARMS, prefix='fifth', description=__doc__)
