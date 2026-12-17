# insurance-menu-design
Python implementation of numerical optimization models for insurance menu design under adverse selection.

# A Numerical Approach to Insurance Menu Design under Adverse Selection

## Author

Xueji Yang
Department of Mathematics and Statistics
University of Calgary

## Overview

This repository contains the Python implementations
developed for my MSc thesis, "A numerical approach
to insurance menu design under adverse selection."

The thesis investigates optimal insurance menu
design under asymmetric information for a finite
number of insured types.

The proposed numerical approach discretizes general
indemnity functions and formulates the resulting
optimization problems as linear and convex quadratic
programs, subject to individual rationality (IR)
and separation compatibility (SC) constraints.

## Repository Contents

- two_type_model.py
  Expected-profit maximization with two insured types.

- three_type_model.py
  Expected-profit maximization with three insured types.

- variance_adjusted_model.py
  Variance-adjusted expected-profit maximization
  with multiple insured types.

## Requirements

- Python 3
- NumPy
- SciPy
- Matplotlib
- CVXPY
- OSQP

## Installation

Install the required packages using:

    pip install -r requirements.txt

## Usage

Run the corresponding Python scripts:

    python two_type_model.py
    python three_type_model.py
    python variance_adjusted_model.py

## Numerical Methods

- Linear programming for expected-profit maximization.
- Convex quadratic programming for variance-adjusted
  expected-profit maximization.

## Thesis

Yang, X. (2026). A numerical approach to insurance
menu design under adverse selection.
MSc Thesis, University of Calgary.
