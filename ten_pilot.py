"""Ten: intersect the caption teacher with the current full-batch student top negative."""
from datasets import fourth_pilot as plan
from fourth_pilot import main
from sixth_pilot import BANK


if __name__ == '__main__':
    main(arms={'agreement': (plan.RANDOM, 'agreement')}, prefix='ten', description=__doc__,
         training_options={'agreement': {'soft_target_features': BANK}})
