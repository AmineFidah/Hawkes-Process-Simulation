# Hawkes Process Simulation

Simulation of a univariate self-exciting (Hawkes) process with exponential kernel by **Ogata's (1981)
thinning algorithm**, written in C++, compiled to WebAssembly and shown in an interactive browser page.

```math
\lambda(t)=\mu+\sum_{t_i<t}\alpha\,e^{-\beta(t-t_i)},\qquad \frac{\alpha}{\beta}<1\ \text{(stationarity)}
```

Each event raises the intensity by $\alpha$, and the excess decays at rate $\beta$. Between events $\lambda$ only
decreases, so its current value bounds it until the next event, which is the bound the thinning step uses.

## Contents

| Path | Content |
|---|---|
| `CPP/Ogarta thinning.cpp` | the simulator: Ogata thinning for the exponential kernel |
| `CPP/bindings.cpp` | WebAssembly bindings (events only, or events plus the thinning bound $\Lambda^*$ at each step) |
| `CPP/build.sh` | compiles both files to `CPP/web/hawkes.js` + `hawkes.wasm` with Emscripten |
| `CPP/web/index.html` | interactive simulator running the compiled C++ |
| `Hawkes.html` | standalone version in plain JavaScript, opens directly in a browser |
| `Explainer/` | Manim animation: the Poisson process as the limit of coin flips (`poisson_from_coins.mp4`) |
| `LaTex/` | notes on why thinning works (work in progress) |

## Run

```bash
cd CPP
python -m http.server 8234 --directory web    # then open http://localhost:8234
```

WebAssembly has to be served over HTTP, so opening `index.html` as a file won't work. `Hawkes.html` needs no
server.

## Build

```bash
cd CPP && ./build.sh          # requires Emscripten (em++)
```

The explainer video is rebuilt with `cd Explainer && ./render.sh` (requires Manim and ffmpeg).

## Reference

Y. Ogata, "On Lewis' simulation method for point processes," *IEEE Transactions on Information Theory*,
IT-27(1), 23–31, 1981.

Related: [GMM-Engine](https://github.com/AmineFidah/GMM-Engine), GMM estimation of a bivariate Hawkes
jump-diffusion on EVE Online market data.
