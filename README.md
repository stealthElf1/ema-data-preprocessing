# EMA Data Preprocessing and Visualization

A collection of Python utility scripts for cleaning, preprocessing, standardizing, and visualizing Ecological Momentary Assessment (EMA) data.

These scripts were developed to support data preparation and exploratory data analysis for further statistical analysis and machine learning.

## Features

- Cleaning raw EMA CSV files to obtain exactly three entries per participant and day
- Splitting CSV datasets into separate files
- Removing unnecessary trailing rows
- Z-score standardization
- Generating histograms to analyze data distributions
- Visualizing distributions across different situations

## Repository Structure

| File / Directory | Description                                                                      |
|---|----------------------------------------------------------------------------------|
| `emaCSVcleaner.py` | Ensures exactly three beeps (morning, noon, and evening) per alias and study day |
| `splitCSV.py` | Splits CSV datasets                                                              |
| `rmv_last_line.py` | Removes the last row of a CSV file                                               |
| `z_score_EMAt.py` | Performs Z-score standardization                                                 |
| `histogramm/` | Scripts for generating histograms and analyzing data distributions               |
| `Input/` | Directory for raw input data                                                     |
| `Output/` | Directory for processed data                                                     |

## Usage

Place the raw CSV files in the `Input/` directory, adjust the file paths and parameters in the respective scripts if necessary, and execute the desired Python script.

## Data Privacy

This repository is intended to contain preprocessing and analysis scripts only. Sensitive participant data and generated datasets must not be shared publicly.

## Project Status

This repository is a collection of research-related utility scripts and is extended as needed. It is not intended to be a standalone software package.