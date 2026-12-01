# Consulting Project / Delivery DataMart

ISE 558 group coursework • Spring 2026

Support engagement managers and PMO teams in comparing planned versus actual delivery hours, tracking delays and monitoring expenses.

## Documented contribution

The Project/Delivery DataMart portion is the user's recorded focus. The complete consulting-firm assignment also includes HR and financial reporting; those are not claimed here as individual implementation.

The later student deliverable defines **FactDeliverableSnapshot**, one row per deliverable per reporting month, superseding an earlier FactDeliverableHours design. Dimensions include project, deliverable, consultant, client, business unit and date. Measures include planned and actual hours, variance, progress, expenses and schedule indicators.

## Evidence

`delivery-datamart-report.md` contains text extracted from the student deliverable. It documents dbt staging/dimension/fact models, quality tests and source-to-mart reconciliation. One reported matching row is PROJ-D4V3 / DEL-C58D, January 2024: planned 18,324.6 hours, actual 823.3, variance -17,501.3.

This is reported coursework evidence, not a newly executed warehouse validation. SQL was embedded in slide screenshots; standalone SQL/dbt files have not been recovered. This package is a design/validation case study and is not advertised as a runnable dbt repository. It omits instructor assignment slides and private Snowflake configuration.


[Download source and evidence package](consulting-data-warehouse.zip)
