# Dependency-free XLSX inspection

`inspect_data` now accepts XLSX and uses bounded ZIP/XML parsing rather than an optional spreadsheet package. It resolves workbook relationships (including non-default paths), shared and inline strings, sparse cell coordinates, booleans, cached/formula values, and date styles. With no `sheet`, it lists worksheets; with one, it profiles and pages rows. Keep workbook member-count, per-member, expanded-size, column, and scan-row limits intact when extending it.
