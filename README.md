# Sales Forecasting
For this project, I'd recommend using [Python (3.12.x)](https://www.python.org/downloads/). For 
managing dependencies, I always use [Poetry](https://python-poetry.org/docs/).
To install Poetry, simply use ```pip install poetry```.

To start, first clone the project, and then move to the project:

```
cd ~/path/to/project/sales_forecasting
```

The ```data``` directory is purposely left empty. You don't usually push your datasets along on
GitHub. Dowload the files the 
[Canvas](https://canvas.uva.nl/courses/59836/pages/final-project-sales-time-series-forecasting-also-see-the-actual-assignment), 
and add them to your own data directory. The data direcotory's contents are in the 
```.gitignore``` file, so you can safely push updates made after adding the datasets.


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
