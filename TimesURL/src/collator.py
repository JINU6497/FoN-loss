from argparse import Namespace
import numpy as np
import random
import torch
from dataclasses import dataclass


@dataclass
class CLDataCollator:
    max_len: int
    args: Namespace
    len_sampling_bound = [0.3, 0.7]
    dense_sampling_bound = [0.4, 0.6]
    pretrain_tasks = 'full2'

    def __call__(self, batch):
        index = None
        if len(batch) and isinstance(batch[0], tuple) and len(batch[0]) == 2 and isinstance(batch[0][1], int):
            index = torch.tensor([b[1] for b in batch], dtype=torch.long)   # SoftCLT
            batch = [b[0] for b in batch]

        batch_size = len(batch)
        D = batch[0][0].size(1)

        time_batch = torch.zeros([batch_size, 2, self.max_len])
        value_batch = torch.zeros([batch_size, 2, self.max_len, D])
        if self.pretrain_tasks == 'full2':
            mask_batch = torch.zeros([batch_size, 2, self.max_len, 2 * D])
        else:
            mask_batch = torch.zeros([batch_size, 2, self.max_len, D])

        mask_old_batch = torch.zeros([batch_size, 2, self.max_len, D])
        for idx, instance in enumerate(batch):
            seq1, seq2 = self._per_seq_sampling(instance)

            v1, t1, m1, m1_old = seq1
            v2, t2, m2, m2_old = seq2

            len1 = v1.size(0)
            len2 = v2.size(0)


            value_batch[idx, 0, :len1] = v1
            time_batch[idx, 0, :len1] = t1
            mask_batch[idx, 0, :len1] = m1
            mask_old_batch[idx, 0, :len1] = m1_old

            value_batch[idx, 1, :len2] = v2
            time_batch[idx, 1, :len2] = t2
            mask_batch[idx, 1, :len2] = m2
            mask_old_batch[idx, 1, :len2] = m2_old

        out = {'value': value_batch, 'time': time_batch, 'mask': mask_batch, 'mask_origin': mask_old_batch}
        if index is not None:
            out['index'] = index
        return out

    def _per_seq_sampling(self, instance):
        '''
        - times is a 1-dimensional tensor containing T time values of observations.
        - values is a (T, D) tensor containing observed values for D variables.
        - mask is a (T, D) tensor containing 1 where values were observed and 0 otherwise.
        '''

        values, times, mask = instance

        selected_indices = self._time_sensitive_cl(times)  # Anchor and Positive based on sampling density

        v1, t1, m1, v2, t2, m2 = [], [], [], [], [], []

        for idx, (v, t, m) in enumerate(zip(values, times, mask)):

            if idx in selected_indices:
                v1.append(v)
                t1.append(t)
                m1.append(m)

            else:
                v2.append(v)
                t2.append(t)
                m2.append(m)

        v1 = torch.stack(v1, dim=0)
        t1 = torch.stack(t1, dim=0)
        m1 = torch.stack(m1, dim=0)

        v2 = torch.stack(v2, dim=0)
        t2 = torch.stack(t2, dim=0)
        m2 = torch.stack(m2, dim=0)

        m1_old, m2_old = m1.clone(), m2.clone()
        if self.pretrain_tasks == 'full2':
            T, D = m1.shape

            m1 = self._seg_masking(mask=m1, timestamps=t1)

            m2 = self._seg_masking(mask=m2, timestamps=t2)

        return (v1, t1, m1, m1_old), (v2, t2, m2, m2_old)

    def _time_sensitive_cl(self, timestamps):

        times = torch.clone(timestamps)
        times = times.reshape(times.shape[0])

        # compute average of pre- and post- interval time for each timestep, except the first and last
        avg_interval_times = [(((times[i] - times[i - 1]) + (times[i + 1] - times[i])) / 2) for i in
                              range(1, times.shape[0] - 1)]
        avg_interval_times.append(times[-1] - times[-2])  # pre-interval time for last timestep becomes its average
        avg_interval_times.insert(0, times[1] - times[0])  # post-interval time for first timestep becomes its average

        # sort the interval times and save its corresponding index, timestep
        # after sorting, the first section would contain the lowest interval times -> dense regions of the sample
        # last section would contain the highest interval times -> sparse regions of the sample
        pairs = [(idx, time, avg_interval_time) for idx, (time, avg_interval_time) in
                 enumerate(zip(times, avg_interval_times))]
        pairs.sort(key=lambda pairs: pairs[2])
        indices = [idx for idx, time, avg_interval_time in pairs]

        # length of the anchor/positive sample
        length = int(np.random.uniform(self.len_sampling_bound[0], self.len_sampling_bound[1], 1)[0] * times.shape[0])
        length = max(length, 1)

        # divide samples in pairs into two regions -> sparse (50%) and dense(50%)
        # sample a fraction, f, of the samples from the dense and the remaining, (1-f), of the samples from the sparse region
        dense_indices = indices[: int(len(indices) / 2)]
        random.shuffle(dense_indices)
        sparse_indices = indices[int(len(indices) / 2):]
        random.shuffle(sparse_indices)

        # 5 - random dense, random sparse CL
        dense_length = int(np.random.uniform(self.dense_sampling_bound[0], self.dense_sampling_bound[1], 1)[0] * length)
        dense_length = max(dense_length, 1)
        sparse_length = length - dense_length

        selected_dense_indices = dense_indices[: dense_length]
        selected_sparse_indices = sparse_indices[: sparse_length]
        selected_dense_indices.extend(selected_sparse_indices)
        selected_indices = set(selected_dense_indices)

        return selected_indices

    def _seg_masking(self, mask=None, timestamps=None):

        '''
        - mask is a (T, D) tensor
        - timestamps is a (T, 1) tensor
        - return: (T, 2*D) tensor
        '''

        D = mask.size(1)
        interp_mask = torch.zeros_like(mask)

        for dim in range(D):



            # time of each masked segment is constant: length of each masked segment may vary depending on the density of the sample in the masked region
            seg_pos = self._time_sensitive_sampling(mask[:, dim], timestamps)

            if len(seg_pos) > 0:
                mask[seg_pos, dim] = 0.0
                interp_mask[seg_pos, dim] = 1.0

        return torch.cat([mask, interp_mask], dim=-1)

    def _time_sensitive_sampling(self, mask, timestamps):

        timestamps = timestamps.reshape(timestamps.shape[0])
        sampled_times = [timestamps[i].item() for i in range(mask.shape[0]) if mask[i] == 1]

        if len(sampled_times) == 0: return []

        sampled_times_start, sampled_times_end = sampled_times[0], sampled_times[-1]

        time_of_masked_segment = (sampled_times_end - sampled_times_start) * self.args.mask_ratio_per_seg

        available_samples_to_sample = [time for time in sampled_times if
                                       time < sampled_times_end - time_of_masked_segment]

        if len(available_samples_to_sample) > 0:
            chosen_time = random.choice(available_samples_to_sample)
        else:
            return []

        masking_times = []
        for i in range(self.args.segment_num):

            masked_segment_start_time = chosen_time
            masked_segment_end_time = masked_segment_start_time + time_of_masked_segment

            idx = sampled_times.index(chosen_time)
            chosen_times = [chosen_time]
            available_samples_to_sample.remove(chosen_time)

            for time in sampled_times[idx + 1:]:
                if time > masked_segment_end_time:
                    break

                if masked_segment_start_time < time and time <= masked_segment_end_time:
                    chosen_times.append(time)

                if time in available_samples_to_sample:
                    available_samples_to_sample.remove(time)

            masking_times.extend(chosen_times)

            for time in sampled_times[: idx][::-1]:
                if time < chosen_time - time_of_masked_segment or time > chosen_time + time_of_masked_segment:
                    break

                if time > chosen_time - time_of_masked_segment and time < chosen_time + time_of_masked_segment and time in available_samples_to_sample:
                    available_samples_to_sample.remove(time)

            if len(available_samples_to_sample) > 0:
                chosen_time = random.choice(available_samples_to_sample)
            else:
                return []

        times = timestamps.tolist()
        seg_pos = [times.index(time) for time in masking_times]
        return list(set(seg_pos))
