import torch.nn as nn


def num_flat_features(x):
    size = x.size()[1:]
    num_features = 1
    for s in size:
        num_features *= s
    return num_features


class VggAcc79F174NOFCRM(nn.Module):
    def __init__(self, in_channels):
        """
        this is the VGG backbone for hybrid fusion strategy, which removed all FC layers
        @param in_channels: the number of input channels. e.g., 7, 9
        """
        super(VggAcc79F174NOFCRM, self).__init__()
        self.con_1 = nn.Conv1d(in_channels, 512, kernel_size=3, padding=1)
        self.con_2 = nn.Conv1d(512, 512, kernel_size=3, padding=1)

        self.con_3 = nn.Conv1d(512, 128, kernel_size=3, padding=1)
        self.con_4 = nn.Conv1d(128, 128, kernel_size=3, padding=1)

        self.con_5 = nn.Conv1d(128, 512, kernel_size=3, padding=1)
        self.con_6 = nn.Conv1d(512, 512, kernel_size=3, padding=1)
        self.con_7 = nn.Conv1d(512, 512, kernel_size=3, padding=1)

        self.max_pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        self.drop_out = nn.Dropout(p=0.25)

    def forward(self, x):
        output = self.con_1(x)
        output = self.relu(output)
        output = self.con_2(output)
        output = self.relu(output)
        output = self.max_pool(output)

        output = self.con_3(output)
        output = self.relu(output)
        output = self.con_4(output)
        output = self.relu(output)
        output = self.max_pool(output)

        output = self.con_5(output)
        output = self.relu(output)
        output = self.con_6(output)
        output = self.relu(output)
        output = self.con_7(output)
        output = self.relu(output)
        return output


