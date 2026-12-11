"""Run the fixed seed-24 confidence-weighting probe on the internal 8K/1K split."""
from datasets import fourth_pilot as plan
from fourth_pilot import main
from sixth_pilot import BANK


ARMS = {'negative': (plan.RANDOM, 'negative_weighting')}


if __name__ == '__main__':
    main(arms=ARMS, prefix='eight', description=__doc__,
         training_options={'negative': {'soft_target_features': BANK}})
