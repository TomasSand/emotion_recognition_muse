from braindecode.datasets import RawDataset, BaseConcatDataset


class CreateDataset:
    def __init__(self):
        self.braindecode_dataset = None

    def create_dataset(self, raw):
        ds = RawDataset(
            raw=raw,
            description={
                "subject": 'test',
                "session": '01'
            }
        )

        self.braindecode_dataset = BaseConcatDataset([ds])