"""Cross rule age with local evidence and delay on exactly paired sensory streams."""
from dataclasses import dataclass

import numpy as np

from .data import block, CONDITIONS
from .evidence_data import correct_responses, evidence_block, packet
from .population import encode


@dataclass
class Cases:
    roles: np.ndarray
    slots: np.ndarray
    last: np.ndarray


def make_cases(spec):
    evidence = spec['task'] == 'evidence'
    rng = np.random.default_rng(spec['test_seed'])
    n = spec['n_histories']
    ages, gaps = spec['rule_ages'], spec['gaps']
    first_limit = 41 if evidence else 19
    unit_limit = 8 if evidence else 2
    local_length = 5 if evidence else 1
    anchor = 2 + first_limit + max(ages)*unit_limit
    result = {}
    for age in ages:
        for gap in gaps:
            width = first_limit+1+age*unit_limit+local_length+gap+1
            shape = (8*n, width)
            result[age, gap] = Cases(np.full(shape, 6, dtype=np.int8), np.zeros(shape, dtype=np.int16),
                                     np.empty(8*n, dtype=np.int64))
    for h in range(n):
        if evidence:
            first = evidence_block(rng)
            middle = [packet(rng) for _ in range(max(ages))]
            first_three = rng.permutation([0,0,1])
            common_last = rng.permutation([0,1])
            votes = [np.r_[first_three, common_last]+2, np.r_[1-first_three, common_last]+2]
        else:
            first = block(rng)
            middle = block(rng, max(ages), rule=0)[1:]
            middle = [middle[j:j+2] for j in range(0, len(middle), 2)]
            votes = [[2], [3]]
        for age in ages:
            ongoing = [t for pair in middle[:age] for t in pair]
            for gap in gaps:
                batch = result[age, gap]
                for j, (digit, cue, query) in enumerate(CONDITIONS):
                    prefix = first + [digit] + ongoing
                    stream = prefix + list(votes[cue]) + [6]*gap + [4+query]
                    end = len(stream)
                    i = 8*h+j
                    batch.roles[i, :end] = stream
                    batch.slots[i, :end] = [*range(1, len(prefix)+1),
                        *range(anchor, anchor+local_length), *range(anchor+local_length, anchor+local_length+gap),
                        anchor+local_length+max(gaps)]
                    batch.last[i] = end-1
    return result


def sensor_cases(designs, n, seed):
    last_slot = max(c.slots.max() for c in designs.values())
    offsets = np.random.default_rng(seed).integers(5, size=(n,last_slot+1))
    rows = np.arange(8*n)[:,None]//8
    return {key:(encode(c.roles.astype('int64'), offsets[rows,c.slots]), c.last) for key,c in designs.items()}


def check_cases(spec, designs, observed):
    n = spec['n_histories']
    truth = (CONDITIONS[:,0] == CONDITIONS[:,1]) & (CONDITIONS[:,1] == CONDITIONS[:,2])
    for (age, gap), c in designs.items():
        assert np.all(c.last.reshape(n,8) == c.last[::8,None])
        x, last = observed[age, gap]
        rows = np.arange(len(x))
        assert np.array_equal(x == 30, c.roles == 6)
        assert np.all(c.roles[rows,last] == 4+np.tile(CONDITIONS[:,2],n))
        if gap:
            assert np.all(x[rows[:,None], last[:,None]-np.arange(1,gap+1)] == 30)
        if spec['task'] == 'evidence':
            end = last-gap-1
            votes = c.roles[rows[:,None],end[:,None]-np.arange(4,-1,-1)]
            assert np.all((votes==3).sum(1) == 2+np.tile(CONDITIONS[:,1],n))
            endings = x[rows[:,None],end[:,None]-np.arange(1,-1,-1)].reshape(n,8,2)
            assert np.all(endings == endings[:,:1])
            # Verify the full-stream answer independently on a sample including all endings.
            for i in range(8*16):
                assert correct_responses(c.roles[i,:last[i]+1])[-1] == truth[i%8]
        # Changing the local gap must preserve every actual impulse before it and the final query.
        x0,last0 = observed[age,0]
        for i in range(0, len(x), 8):
            assert np.array_equal(x[i,:last0[i]], x0[i,:last0[i]])
            assert x[i,last[i]] == x0[i,last0[i]]
    return dict(histories=n, endings=8, answer_by_majority=spec['task']=='evidence',
                common_final_two_votes=spec['task']=='evidence', all_gap_inputs_paired=True)
