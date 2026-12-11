# Build the SCvx documentation

From the repository root, using Julia 1.12:

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --threads=4 --project=docs docs/make.jl
```

Open `docs/build/index.html`. The build executes the scripts in `tutorials/` and
copies the original Julia sources into the site so readers can download them.

The Documentation workflow builds pull requests and publishes builds from `main`.
In the GitHub repository settings, set **Pages → Build and deployment → Source**
to **GitHub Actions** before the first deployment.
