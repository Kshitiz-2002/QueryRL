"""QueryRL: does reinforcement learning with an execution reward help text-to-SQL?"""

import os

# Without this, TRL downloads compute kernels from the Hub while training. That is unpinned code,
# and it needs triton, which has no Windows build.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
