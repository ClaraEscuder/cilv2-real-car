import torch
import torchvision.transforms.functional as TF
import numpy as np

from configs import g_conf, merge_with_yaml, set_type_of_process
from network.models_console import Models
from dataloaders.transforms import encode_directions_4, encode_directions_6


class CILv2Wrapper(object):
    def __init__(self, model_config: str = None, model_weights: str = None):
        g_conf.immutable(False)
        merge_with_yaml(model_config)
        set_type_of_process('none', root='./CILv2_multiview')
        self._model = Models(g_conf.MODEL_TYPE, g_conf.MODEL_CONFIGURATION)
        self._init_model(model_weights, model_config)
        self._t_norm_mean = torch.from_numpy(np.asarray(g_conf.IMG_NORMALIZATION['mean'])).float().view(3,1,1)
        self._t_norm_std = torch.from_numpy(np.asarray(g_conf.IMG_NORMALIZATION['std'])).float().view(3,1,1)

    def _init_model(self, weights_file, config_file=None):
        checkpoint = torch.load(weights_file, map_location='cuda:0')['model']
        self._model.load_state_dict(checkpoint)
        self._model.cuda()
        self._model.eval()

    def preprocess_data(self, data: dict):
        data['speed'] = abs(data['speed'] - g_conf.DATA_NORMALIZATION['speed'][0]) / (g_conf.DATA_NORMALIZATION['speed'][1] - g_conf.DATA_NORMALIZATION['speed'][0])
        if data['direction'] == 0.0:
            data['direction'] = 4.0
        if g_conf.DATA_COMMAND_CLASS_NUM == 4:
            data['direction'] = encode_directions_4(data['direction'])
        elif g_conf.DATA_COMMAND_CLASS_NUM == 6:
            data['direction'] = encode_directions_6(data['direction'])
        return data

    def process_image(self, image):
        image = np.array(image)
        image = torch.from_numpy(image).float().permute(2, 0, 1)
        image = image / 255.0
        image = (image - self._t_norm_mean) / self._t_norm_std
        return image

    @torch.no_grad()
    def forward(self, data: dict, return_instance=False):
        speed = [torch.cuda.FloatTensor([data['speed']]).unsqueeze(0)]
        if g_conf.DATA_COMMAND_ONE_HOT:
            direction = [torch.cuda.FloatTensor(data['direction']).unsqueeze(0).cuda()]
        else:
            direction = [torch.cuda.LongTensor(data['direction']).unsqueeze(0).cuda()]

        if isinstance(data['img1'], list):
            norm_rgb = [[self.process_image(img).unsqueeze(0).cuda()] for img in data['img1']]
        else:
            t_img = self.process_image(data['img1']).unsqueeze(0).cuda()
            norm_rgb = [[t_img]]

        actions_outputs, _, attn_weights = self._model.forward_eval(norm_rgb, direction, speed)
        last_action_outputs = actions_outputs.detach().cpu().numpy().squeeze()
        steer, acceleration = last_action_outputs
        return {'steer': steer, 'acceleration': acceleration}


def main(args=None):
    pass

if __name__ == '__main__':
    main()
