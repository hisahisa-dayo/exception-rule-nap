# Exception-Rule-Based Next Activity Prediction

## 1. Environment setup

### 1.1 Requirements

The implementation has been tested on Windows with:

- Python 3.10
- NumPy 1.23.5
- pandas 1.5.3
- scikit-learn 1.2.2
- SciPy 1.10.1
- TensorFlow 2.10.1
- PM4Py 2.7.23.3
- graphviz 0.21
- Matplotlib 3.10.9
- Streamlit 1.65.0


### 1.2 Create a Conda environment

Open Anaconda Prompt or PowerShell and run:

```powershell
conda create -n watanabe python=3.10 -y
conda activate watanabe
```

Install the packages required for both the experiments and the toolkit:

```powershell
python -m pip install numpy==1.23.5 pandas==1.5.3 scikit-learn==1.2.2 scipy==1.10.1
python -m pip install tensorflow==2.10.1 pm4py==2.7.23.3 graphviz==0.21
python -m pip install matplotlib==3.10.9 streamlit==1.65.0
```

For the toolkit alone, the smaller dependency file can be used instead:

```powershell
python -m pip install -r requirements-toolkit.txt
```

### 1.3 Install Graphviz

The Python `graphviz` package does not include the Graphviz executable. Install
Graphviz separately from the [official Graphviz download
page](https://graphviz.org/download/) and add its `bin` directory to `PATH`.


## 2. Running experiments

### 2.1 Run one experiment

`main.py` performs case-level 10-fold cross-validation. The following example
runs the proposed method on Helpdesk with Markov order 3 and an exception-rule
error threshold of 0.50:

```powershell
python main.py `
  --data-set Helpdesk.csv `
  --experiment-method proposed `
  --markov-order 3 `
  --error-threshold 0.50 `
  --router-label-oof-folds 5 `
  --local-transition-min-support 20
```

Available methods are:

| Argument | Method |
|---|---|
| `proposed` | Proposed rule-local subprocess model |
| `proposed_case_wide` | Case-wide subprocess model |
| `single_pm` | Single n-th-order Markov process model |
| `bi_lstm` | Bi-LSTM baseline |
| `transformer_process` | ProcessTransformer baseline |
| `transformer_one_tr` | One-Tr baseline |
| `transformer_switch` | Switch Transformer baseline |
| `best` | BEST baseline |


### 2.2 Sweep the Markov order

`main_loop.py` evaluates Markov orders 1 through 7 on all configured event
logs. The error threshold is fixed at 0.50.

```powershell
python main_loop.py --method proposed
```

### 2.3 Sweep the exception-rule threshold

`main_loop_err.py` evaluates the proposed method with
`error_threshold = 0.1, 0.2, ..., 0.9`, while fixing the Markov order at 3:

```powershell
python main_loop_err.py
```

### 2.4 Generate sensitivity-analysis figures

After the Markov-order and error-threshold experiments are complete, generate
the PDF figures with:

```powershell
python plot.py
```

The figures are saved in `figures/` and include:


## 3. Toolkit

The Streamlit toolkit provides an interactive view of the proposed method. It
can be used to:

- Select a CSV event log from `data/`
- Configure the Markov order, error threshold, and decision-tree depth
- Inspect the main process model
- Select and visualize rule-specific subprocess models
- Read each exception rule as a list of attribute conditions
- Inspect the attributes that contribute to each rule
- Browse the complete exception-rule list

Install the toolkit dependencies if they are not already available:

```powershell
conda activate watanabe
python -m pip install -r requirements-toolkit.txt
```

Launch the toolkit:

```powershell
python launcher.py
```

Streamlit opens the toolkit in the default web browser.

The toolkit uses an 80/20 case-level train/test split for interactive analysis.
It is intended for model inspection and demonstration; the results reported in
the experimental evaluation should be generated with `main.py`, which uses
10-fold cross-validation.
