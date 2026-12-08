# Internal helpers shared by the unify functions and the functions that call C++.

# Builds the "<node>-<tree>" keys used to turn node ids into row numbers.
# paste0() writes whole doubles such as 1e5 in scientific notation ("1e+05"), so
# a child id stored as a double would not match the same node id stored as an
# integer (e.g. ranger::treeInfo() returns integer nodeID but double leftChild).
node_tree_key <- function(node, tree) {
  if (is.numeric(node)) node <- format(node, scientific = FALSE, trim = TRUE)
  if (is.numeric(tree)) tree <- format(tree, scientific = FALSE, trim = TRUE)
  paste0(node, "-", tree)
}

# The C++ code follows Yes, No and Missing as row indices without bounds checks,
# so an internal node with a missing or out of range child would crash R.
check_unified_structure <- function(model) {
  n <- nrow(model)
  internal <- !is.na(model$Feature)
  invalid <- function(idx) is.na(idx) | idx < 1 | idx > n
  bad <- internal & (invalid(model$Yes) | invalid(model$No) |
                       (!is.na(model$Missing) & invalid(model$Missing)))
  if (any(bad)) {
    stop("Unified model is not valid: ", sum(bad), " internal node(s) have a child that is not a row of the model ",
         "(first one: tree ", model$Tree[bad][1], ", node ", model$Node[bad][1], ").")
  }
  invisible(TRUE)
}

# Values that become NA when converted to numeric (e.g. character columns) would
# be treated as missing by the C++ code, which crashes R for models without
# missing value support and silently changes the result for the others.
check_numeric_data <- function(x) {
  x <- as.data.frame(x)
  becomes_na <- vapply(x, function(col) {
    any(is.na(suppressWarnings(as.numeric(col))) & !is.na(col))
  }, logical(1))
  if (any(becomes_na)) {
    stop("Column(s) ", paste(names(x)[becomes_na], collapse = ", "),
         " cannot be converted to numbers. Use numeric (or factor) columns.")
  }
  invisible(TRUE)
}
