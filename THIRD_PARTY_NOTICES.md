# Third-party dependencies

## External policy dependency

MOP imports `PointNetEncoderXYZ`, `ConditionalUnet1D`, `LinearNormalizer`, and `BasePolicy` from the `diffusion_policy_3d` package, part of [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) by Yanjie Ze and collaborators. See the [upstream MIT license](licenses/3d-diffusion-policy-MIT.txt).

Install the pinned dependency from the MOP repository root before installing MOP:

```bash
git clone https://github.com/YanjieZe/3D-Diffusion-Policy.git
git -C 3D-Diffusion-Policy checkout 47385d9d6f5bde3f2ebdf2400ecb8261cc9e6b97
python -m pip install -e ./3D-Diffusion-Policy/3D-Diffusion-Policy
```

## Other dependencies

The RGB backbone uses TorchVision's ResNet-18. Diffusion schedules are implemented
with Hugging Face Diffusers. These packages retain their respective licenses.
Pretrained image weights are optional and are not distributed here.
