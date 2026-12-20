# Licence of the DIRECT / DIRECT-L port

`src/methods/direct_core.h` is a C++ port of `src/algs/cdirect/cdirect.c`
from NLopt (https://github.com/stevengj/nlopt), written by Steven G. Johnson.
That file is distributed under the MIT licence below, which also covers the port.

```
Copyright (c) 2007-2014 Massachusetts Institute of Technology

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Reference check

The port was compared with NLopt 2.11 (Python wheel), `GN_DIRECT` and
`GN_DIRECT_L`, with `magic_eps` = 0 and 1e-4, on a shifted sphere, Rosenbrock,
a shifted Rastrigin and a shifted Ackley function in n = 2, 3, 5, 10, 20
(5000 evaluations), and in n = 30 (100 000 evaluations, 4 cases). Both
programs called the same compiled objective function. In all 84 cases the
sequence of objective values was identical, evaluation by evaluation.
