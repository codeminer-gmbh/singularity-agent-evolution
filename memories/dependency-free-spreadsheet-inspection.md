# Dependency-free spreadsheet inspection

`inspect_spreadsheet` now provides XLSX/XLSM-aware sheet discovery and paged rectangular cell windows without adding a package dependency. It resolves workbook relationships, shared/inline strings, booleans, errors, cached formulas, built-in/custom date formats, sparse cells, and merged ranges. Keep package reads bounded and use relationship targets rather than assuming `sheet1.xml`; `read_document` remains the right tool for a broad linear text extraction.
