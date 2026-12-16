import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# writes the re-timed state/action into the copied dataset's parquet with the exact same arrow schema
# usage: python retime_write.py OLD_ROOT NEW_ROOT RETIME_NPZ OUT_NPZ   (NEW_ROOT starts as a copy of OLD_ROOT)
OLD, NEW, NPZ = sys.argv[1], sys.argv[2], sys.argv[3]
P = 'data/chunk-000/file-000.parquet'
old = pq.read_table(f'{OLD}/{P}')
d = np.load(NPZ)
S0, A0 = np.stack(old['observation.state'].to_numpy(zero_copy_only=False)), np.stack(old['action'].to_numpy(zero_copy_only=False))   # [N, 14]
assert np.array_equal(d['episode_index'], old['episode_index'].to_numpy())
assert np.array_equal(d['state'][:, [6, 13]].view(np.uint32), S0[:, [6, 13]].view(np.uint32)), 'gripper state changed'
assert np.array_equal(d['action'][:, [6, 13]].view(np.uint32), A0[:, [6, 13]].view(np.uint32)), 'gripper action changed'

new = old
for name, val in [('observation.state', d['state']), ('action', d['action'])]:
    i = new.schema.get_field_index(name)
    new = new.set_column(i, new.schema.field(i), pa.array(val.tolist(), type=new.schema.field(i).type))
assert new.schema.equals(old.schema, check_metadata=True)
pq.write_table(new, f'{NEW}/{P}')

back = pq.read_table(f'{NEW}/{P}')
assert back.schema.equals(old.schema, check_metadata=True) and back.num_rows == old.num_rows
for c in old.column_names:
    if c not in ('observation.state', 'action'):
        assert back[c].equals(old[c]), c
S1, A1 = np.stack(back['observation.state'].to_numpy(zero_copy_only=False)), np.stack(back['action'].to_numpy(zero_copy_only=False))
assert np.array_equal(S1, d['state']) and np.array_equal(A1, d['action'])
print('schema', back.schema.field('observation.state').type, back.schema.field('action').type)
ARM = list(range(0, 6)) + list(range(7, 13))
ch = np.abs(S1[:, ARM] - S0[:, ARM])
print(f'arm state change vs old: p50 {np.median(ch) * 1000:.2f} p99 {np.percentile(ch, 99) * 1000:.2f} max {ch.max() * 1000:.2f} mrad; grippers bit-identical')
ep = back['episode_index'].to_numpy()
for e in np.unique(ep):
    r = np.where(ep == e)[0]
    assert np.array_equal(A1[r[:-1]][:, ARM], S1[r[1:]][:, ARM])          # action[k] = state[k+1] inside each episode
print('action[k] == state[k+1] (arm) in every episode; WRITE_DONE')
np.savez(sys.argv[4], state=S1, action=A1, episode_index=ep)
