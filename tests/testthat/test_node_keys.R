test_that("node keys do not use scientific notation", {
  expect_equal(node_tree_key(100000, 0), "100000-0")
  expect_equal(node_tree_key(c(1e5, 2e6, NA), c(1, 1, 1)), c("100000-1", "2000000-1", "NA-1"))
  expect_equal(node_tree_key(100000, 0), node_tree_key(100000L, 0L))
})

test_that("ranger trees with node ids of 1e5 and more are unified (#13)", {
  # ranger::treeInfo() returns integer nodeID but double leftChild/rightChild,
  # and paste0(1e5) is "1e+05", so these children were not found and R crashed.
  tree <- data.table::data.table(
    nodeID = c(0L, 100000L, 200000L),
    leftChild = c(100000, NA, NA),
    rightChild = c(200000, NA, NA),
    splitvarName = c("x", NA, NA),
    splitval = c(0.5, NA, NA),
    prediction = c(NA, 1, 2)
  )
  data <- data.frame(x = c(0.1, 0.2, 0.9), z = 0)
  unified <- ranger_unify.common(x = list(tree), n = 1, data = data, feature_names = c("x", "z"))
  expect_equal(unified$model$Yes, c(2L, NA, NA))
  expect_equal(unified$model$No, c(3L, NA, NA))
  expect_equal(unified$model$Cover, c(3L, 2L, 1L))
  expect_equal(predict(unified, data), c(1, 1, 2))
})

if (requireNamespace("ranger", quietly = TRUE)) {
  test_that("non-numeric columns give an error instead of crashing R", {
    set.seed(1)
    data <- data.frame(x = runif(100), grp = sample(c("a", "b"), 100, TRUE))
    data$y <- data$x + (data$grp == "b")
    model <- ranger::ranger(y ~ ., data = data, num.trees = 2, num.threads = 1)
    expect_error(ranger.unify(model, data), "grp cannot be converted to numbers")

    data$grp <- factor(data$grp)
    unified <- ranger.unify(model, data)
    data$grp <- as.character(data$grp)
    expect_error(treeshap(unified, data[1:2, ], verbose = FALSE), "grp cannot be converted to numbers")
    expect_error(predict(unified, data[1:2, ]), "grp cannot be converted to numbers")
  })

  test_that("a unified model with a missing child gives an error instead of crashing R", {
    set.seed(1)
    data <- data.frame(x1 = runif(100), x2 = runif(100))
    data$y <- data$x1 + data$x2
    model <- ranger::ranger(y ~ ., data = data, num.trees = 2, num.threads = 1)
    unified <- ranger.unify(model, data)
    unified$model$Yes[1] <- NA
    expect_error(treeshap(unified, data[1:2, 1:2], verbose = FALSE), "Unified model is not valid")
    expect_error(set_reference_dataset(unified, data[, 1:2]), "Unified model is not valid")
  })
}
