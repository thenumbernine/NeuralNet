[![BuyMeACoffee](https://img.shields.io/badge/BuyMeA-Coffee-tan.svg)](https://buymeacoffee.com/thenumbernine)<br>

### Neural Net

This is just a simple back-propagataion neural network class I made.

Bias value is baked into the vector memory (debug asserts make sure it's not overwritten).

Vectors are 4-float aligned for future/smart-compiler SIMD optimizations.

Everything is in templates.

There's also some auto C++ Lua binding code that is in the `luabinding` folder.
