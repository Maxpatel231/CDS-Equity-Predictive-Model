# CDS–Equity Predictive Modeling

A two-stage regression framework investigating whether idiosyncratic CDS spread movements contain information about subsequent equity returns.

## Project Overview

This project:

- Removes broad equity-market exposure using rolling CAPM regressions
- Hed­ges CDS returns using equity and CDS-index factors
- Extracts idiosyncratic equity and CDS residuals
- Tests whether lagged CDS residuals predict future equity residuals
- Compares rolling boxcar and exponentially weighted regression models

## Data Notice

The raw CDS dataset is not included because it was obtained through a licensed academic data source.

Equity prices are downloaded separately and are also excluded from this repository.
