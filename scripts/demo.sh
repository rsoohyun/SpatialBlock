#!/bin/bash

direct_model_path="rsoohyun/SpatialBlock-3B-direct"
reason_model_path="rsoohyun/SpatialBlock-3B-reason"
image_dir="./assets"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

question="Question : Here is an image of a 3D structure made of block.<image>
Based on the images, how does the 3D structure appear when flip vertically?
Options:
A.<image>
B.<image>
C.<image>
D.<image>"

python src/demo.py \
    --model_name_or_path $direct_model_path \
    --images \
        $image_dir/image1.png \
        $image_dir/image2.png \
        $image_dir/image3.png \
        $image_dir/image4.png \
        $image_dir/image5.png \
    --text "$question" \
    --max_new_tokens 16

python src/demo.py \
    --model_name_or_path $reason_model_path \
    --images \
        $image_dir/image1.png \
        $image_dir/image2.png \
        $image_dir/image3.png \
        $image_dir/image4.png \
        $image_dir/image5.png \
    --text "$question" \
    --cot \
    --max_new_tokens 1024

# Expected output on this example (ground-truth answer: B)
#
# SpatialBlock-3B-direct
#   B
#
# SpatialBlock-3B-reason
#   1. Observing the original image, we can see that the red block is on top of the 3D structure.
#   2. When flipping the structure vertically, the red block will move to the bottom, and the other blocks will rearrange their positions.
#   3. Looking at the options, we can see that option B shows the 3D structure with the red block on the bottom and the other blocks in a similar arrangement to the original image.
#   4. Therefore, when the 3D structure is flipped vertically, it will appear as in option B.
#
#   Based on the reasoning, the correct answer is:
#   <answer>B</answer>
