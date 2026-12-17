"""The exercise of lesson 3: a design (`designs.py`), the training (`harness.py`) and
the study that searches the design (`study.py`). README.md walks through them."""

import logging

# on macOS, torch warns about redirects of its distributed launcher, which nothing here
# uses
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(
    logging.ERROR
)
