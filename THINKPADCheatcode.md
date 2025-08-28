# for running in office PC ->

## step 0: Clone the repository and checkout ``` rishi``` branch
```
mkdir C:\projects
cd C:\projects
git clone --branch rishi https://github.com/hacker-yati12/Anomaly-Detection-AA-CLIP-MTP.git
cd Anomaly-Detection-AA-CLIP-MTP
```


## Step 1: Prepare a short-path virtual environment -> This avoids Windows path-length issues and isolates your environment.
```
mkdir C:\venvs
```

Create the environment:
```
python -m venv C:\venvs\anomaly
```

select Python interpreter from 'anomaly' env
```
Open VSCode in the project's directory (i.e. C:\projects) > ctrl + shift + p -> "select interpreter">Enter interpreter path...>Find> paste in path or search: "C:\venvs\anomaly\Scripts\" > Python
```
Open terminal (ctrl + `) -> click drop down near Plus sign > select cmd -> this should automatically activate 'anomaly' env (it should look like below)
```
(anomaly) C:\projects\anomalyDetection>
```

or mannualy activate it ->
Activate it:
```
C:\venvs\anomaly\Scripts\activate.bat
```

## Step 2: Upgrade pip
```
python -m pip install --upgrade pip
```

## Step 3: Install dependencies
```
pip install -r requirements.txt
```

## step 4: Run debug mode -> with Focused file TESTING.py (or anything you want to test)