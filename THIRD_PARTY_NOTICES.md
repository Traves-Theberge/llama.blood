# Third-party notices

`src/backend.blood`, `src/quant.blood`, `src/mathf.blood`, `src/sampler.blood`, `src/chat.blood`, `src/server.blood`, `src/grammar.blood`, `src/schema.blood`, `src/resize.blood`, `src/vision.blood`, `src/vision_math.blood`, `src/pictures.blood`, `src/media.blood`, `src/tower.blood`, `src/hearing.blood` and `src/mel.blood` port algorithms from ggml / llama.cpp:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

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
```

`sin_cos`, `libm_exp`, `log`, `log2` and `pow` in `src/mathf.blood` port `sinf`, `cosf`, `expf`, `logf`, `log2f` and `powf` from Arm Optimized Routines, used here under the MIT License:

```text
Copyright (c) 2017-2019, Arm Limited.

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
```

`number` and its table in `src/json.blood` port the Grisu2 implementation of JSON for Modern C++ by Niels Lohmann, which is based on work by Florian Loitsch. Both are under the MIT License: see [docs/licenses/nlohmann-json.txt](docs/licenses/nlohmann-json.txt).

`src/png.blood` and `src/jpeg.blood` follow [stb_image](https://github.com/nothings/stb) by Sean Barrett and others, which is in the public domain.

`src/wav.blood`, `src/flac.blood`, `src/mp3.blood`, `src/mp3_tables.blood` and `src/sound.blood` follow [miniaudio](https://github.com/mackron/miniaudio) and its dr_wav, dr_flac and dr_mp3 by David Reid, which are in the public domain. dr_mp3 is based on [minimp3](https://github.com/lieff/minimp3), which is under CC0.

`src/forms.blood` follows the form parser of [cpp-httplib](https://github.com/yhirose/cpp-httplib) by Yuji Hirose, and `erf` in `src/mathf.blood` ports `erff` from [CORE-MATH](https://core-math.gitlabpages.inria.fr) by Alexei Sibidanov. Both are under the MIT License: see [docs/licenses/cpp-httplib.txt](docs/licenses/cpp-httplib.txt) and [docs/licenses/core-math.txt](docs/licenses/core-math.txt).

`Picture.resized` in `src/resize.blood` follows Pillow's `Resample.c`, by way of llama.cpp:

```text
The Python Imaging Library (PIL) is

    Copyright © 1997-2011 by Secret Labs AB
    Copyright © 1995-2011 by Fredrik Lundh and contributors

Pillow is the friendly PIL fork. It is

    Copyright © 2010 by Jeffrey 'Alex' Clark and contributors

Like PIL, Pillow is licensed under the open source MIT-CMU License:

By obtaining, using, and/or copying this software and/or its associated
documentation, you agree that you have read, understood, and will comply
with the following terms and conditions:

Permission to use, copy, modify and distribute this software and its
documentation for any purpose and without fee is hereby granted,
provided that the above copyright notice appears in all copies, and that
both that copyright notice and this permission notice appear in supporting
documentation, and that the name of Secret Labs AB or the author not be
used in advertising or publicity pertaining to distribution of the software
without specific, written prior permission.

SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
```

The website uses the fonts Grenze Gotisch and Grenze by Omnibus-Type, cut down to the characters it needs, under the SIL Open Font License 1.1: see [`tools/site/assets/OFL.txt`](tools/site/assets/OFL.txt).
