"""Build lenz_v3.py from lenz_v2b.py:  python make_v3.py <lenz_v2b.py> <out lenz_v3.py>
Only change: the GP uses BoTorch's default SingleTaskGP kernel (dimension-scaled lengthscale prior, no ScaleKernel,
default noise prior) instead of our hand-built ScaleKernel(Matern 2.5 ARD) with no priors.  Everything else is unchanged.
The lengthscale-bounded retry used by the fallback path keeps the old kernel (it is only a rescue path)."""
import hashlib, sys
src = open(sys.argv[1]).read()
BASE_MD5 = "6b4b9cd92e150b948a042cb9742a9121"
got = hashlib.md5(open(sys.argv[1], "rb").read()).hexdigest()
if got != BASE_MD5:
    sys.exit("input md5 %s differs from expected %s" % (got, BASE_MD5))

def swap(s, old, new, start=0):
    k = s.index(old, start)
    return s[:k] + new + s[k + len(old):]

# 1. single-objective build(): default kernel
src = swap(src,
    "        kern = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=len(names)))\n"
    "        model = SingleTaskGP(X, y, covar_module=kern, outcome_transform=Standardize(m=1))\n",
    "        model = SingleTaskGP(X, y, outcome_transform=Standardize(m=1))   # BoTorch default kernel + priors\n")

# 2. build_multi(): default kernel, except the ls_min rescue path
i = src.index("def build_multi(")
src = swap(src,
    "        kern = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=len(names), lengthscale_constraint=lc))\n",
    "        kern = (ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=len(names), lengthscale_constraint=lc))\n"
    "                if ls_min else None)   # None -> BoTorch default kernel + priors\n", i)

# 3. diagnostics: default kernel has no base_kernel
src = swap(src,
    "        ls = model.covar_module.base_kernel.lengthscale.reshape(-1)\n",
    "        ls = getattr(model.covar_module, \"base_kernel\", model.covar_module).lengthscale.reshape(-1)\n")
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2], len(src.splitlines()), "lines")
