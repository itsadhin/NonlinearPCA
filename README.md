# Nonlinear PCA

### Clone the repo
```bash
git clone --depth 1 https://github.com/itsadhin/NonlinearPCA
cd NonlinearPCA
```

### Create venv and add required packages

#### Create venv
```bash
python -m venv venv
```

#### For Linux Users
```bash
source venv/bin/activate
pip install -r packages.txt
```

#### For Windows users
```bash
venv\Scripts\activate
pip install -r packages.txt
```

## How to use this

```python
from nlpca import NLPCA

nlpca = NLPCA(n_components=2, hidden_dims=(64, 32), max_iter=200,batch_size=256, random_state=0, verbose=True)
nlpca.fit(X) 
```

X is the dataset and it must be 2D, it is also prefered to reduce dimension lineraly using PCA before running NLPCA.
