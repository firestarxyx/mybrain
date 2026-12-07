import time
from update_conversations import update_conversations_once
from update_slices import update_slices_once

t0 = time.time()
print("=== update_conversations_once ===", flush=True)
update_conversations_once()
print(f"conversations done in {time.time()-t0:.1f}s", flush=True)

t1 = time.time()
print("=== update_slices_once ===", flush=True)
update_slices_once()
print(f"slices done in {time.time()-t1:.1f}s", flush=True)

print("=== PIPELINE COMPLETE ===", flush=True)
