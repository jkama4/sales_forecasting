# Sales Forecasting
For this project, I'd recommend using [Python (3.12.x)](https://www.python.org/downloads/). For 
managing dependencies, I always use [Poetry](https://python-poetry.org/docs/).
To install Poetry, simply use ```pip install poetry```.

To start, first clone the project, and then move to the project:

```
cd ~/path/to/project/sales_forecasting
```

## No venv (not recommended)
To set up everything without  using a virtual env, which I strongly discourage, simply use 
```pip install requirements.txt```.

## Setting up the Environment
The first step is to install Poetry globally (if you haven't done so already):
```
pip install poetry
```

Move to the project directory:

```
cd ~/path/to/sales_forecasting # NOTE: NOT the one in /src !!!
```

Create the virtual environment:

```
poetry install
```

Activate it:

```
$(poetry env activate) # for macOS or Linux
poetry env activate # for Windows
```

Or use `poetry shell` as an alternative.
