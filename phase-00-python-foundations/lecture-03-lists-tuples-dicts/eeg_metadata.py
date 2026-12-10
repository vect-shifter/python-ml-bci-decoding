"""Print the header of one EEG recording from a single dictionary."""

eeg_metadata = {
    "subject_id": "S001",
    "session": 1,
    "task": "motor imagery, left hand versus right hand",
    "sampling_rate_hz": 250,
    "channels": ["Fz", "C3", "Cz", "C4", "Pz", "Oz"],
    "data_shape": (288, 6, 985),   # (trials, channels, time points)
    "is_filtered": False,
}

print(f"Subject:        {eeg_metadata['subject_id']}")
print(f"Session:        {eeg_metadata['session']}")
print(f"Task:           {eeg_metadata['task']}")
print(f"Sampling rate:  {eeg_metadata['sampling_rate_hz']} Hz")
print(f"Channel count:  {len(eeg_metadata['channels'])}")
print(f"First channel:  {eeg_metadata['channels'][0]}")
print(f"Last channel:   {eeg_metadata['channels'][-1]}")
print(f"Motor channels: {eeg_metadata['channels'][1:4]}")
print(f"Data shape:     {eeg_metadata['data_shape']}")
print(f"Trials:         {eeg_metadata['data_shape'][0]}")
print(f"Time points:    {eeg_metadata['data_shape'][2]}")
print(f"Filtered:       {eeg_metadata['is_filtered']}")
print(f"Notes:          {eeg_metadata.get('notes', 'no notes recorded')}")

trials, channels, time_points = eeg_metadata["data_shape"]
duration_s = time_points / eeg_metadata["sampling_rate_hz"]
print(f"Trial length:   {duration_s:.2f} s ({trials} x {channels} x {time_points})")
