# Serum box attribution

The mesh and texture come from [Google Scanned Objects](https://arxiv.org/abs/2204.11918)
by Laura Downs et al. (2022). They are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [MuJoCo source model](https://github.com/kevinzakka/mujoco_scanned_objects/tree/6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c/models/Perricone_MD_Neuropeptide_Facial_Conformer)
is part of Kevin Zakka's Scanned Objects MuJoCo Models. Its MJCF is licensed under the MIT license below.

ShakeBench uses the original mesh and texture at their native scale. The MJCF centers the visual geometry,
replaces the convex decomposition with a single bounding box, and adds robosuite support sites.
The 97 g mass and 0.35 tabletop friction coefficient are simulation parameters.

## MIT License

Copyright (c) 2022, Kevin Zakka

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
