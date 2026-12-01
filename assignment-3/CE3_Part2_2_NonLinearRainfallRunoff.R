# =======================================================================
# 02427 Advanced Time Series Analysis -- Computer Exercise 3
# Part 2.2: Non-linear rainfall-runoff with an overflow structure
# Estimated with ctsmTMB (continuous-discrete state-space ML estimation)
# =======================================================================
#
# Data: ex2_overflow.csv -- similar to the Part 2.1 dataset, except the
# runoff stays at (approximately) zero for the first couple of hours
# before rising sharply, indicating an overflow structure somewhere in
# the system.
#
# Model (Question 2.2): a 3-state cascade reusing the n=2 (3-state)
# linear reservoir structure from Part 2.1 for the "normal" downstream
# path, plus a sigmoid-gated overflow branch out of the second reservoir
# (X2) into the third, separately observed overflow facility (X3):
#
#   dX1 = (A*U - (2/K)*X1) dt + sigma*dw1                          (ground)
#   dX2 = ((2/K)*X1 - (2/K)*X2 - (2/K_overflow)*X2*q(X2)) dt + sigma*dw2
#   dX3 = (2/K_overflow)*X2*q(X2) dt + sigma*dw3     (overflow facility, observed)
#   Y   = X3 + e,  e ~ N(0, sigma_obs^2)
#   q(x) = 1 / (1 + exp(-alpha*(x - beta)))                   (sigmoid gate)
#
# All three states share one process-noise parameter sigma. A, K,
# K_overflow, alpha, beta, sigma and sigma_obs are all estimated freely
# in a single call to estimate() -- no parameters need to be fixed.
#
# Question 2.1's linear baseline (ignoring the overflow entirely) is
# fitted first, for comparison, using the same n=2 cascade but with the
# overflow branch removed.
# =======================================================================

library(ctsmTMB)

dir.create("r_output", showWarnings = FALSE)
dir.create("latex/Images/part-2", showWarnings = FALSE, recursive = TRUE)
summary_file <- "r_output/part22_summary.txt"
if (file.exists(summary_file)) file.remove(summary_file)

# -----------------------------------------------------------------------
# Helper: write a fitted model's estimates, std. errors, correlation
# matrix (Question 2.3) and NLL to the summary file.
# -----------------------------------------------------------------------
log_summary <- function(label, fit) {
  cat("\n====", label, "====\n", file = summary_file, append = TRUE)

  cat("Estimates:\n", file = summary_file, append = TRUE)
  est <- tryCatch(fit$par.fixed, error = function(e) NULL)
  if (!is.null(est)) {
    cat(capture.output(print(est)), file = summary_file, append = TRUE, sep = "\n")
  } else {
    cat("  (fit$par.fixed not available)\n", file = summary_file, append = TRUE)
  }

  se <- tryCatch(sqrt(diag(fit$cov.fixed)), error = function(e) NULL)
  if (!is.null(se)) {
    cat("\nStandard errors:\n", file = summary_file, append = TRUE)
    cat(capture.output(print(se)), file = summary_file, append = TRUE, sep = "\n")
  }

  corr <- tryCatch(cov2cor(fit$cov.fixed), error = function(e) NULL)
  if (!is.null(corr)) {
    cat("\nCorrelation matrix (Question 2.3):\n", file = summary_file, append = TRUE)
    cat(capture.output(print(corr)), file = summary_file, append = TRUE, sep = "\n")
  }

  nll <- tryCatch(fit$nll, error = function(e) NA)
  if (is.list(nll)) nll <- tryCatch(nll$value, error = function(e) NA)
  cat("\nNLL:", nll, "\n", file = summary_file, append = TRUE)
}

# -----------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------
data <- read.csv("data/ex2_overflow.csv")
data$timestamp <- as.POSIXct(data$timestamp, tz = "UTC")
data$t <- as.numeric(difftime(data$timestamp, data$timestamp[1], units = "hours"))
fit_data <- data.frame(t = data$t, U = data$rainfall, Y = data$stormwater)

png("latex/Images/part-2/part22_data.png", width = 850, height = 450)
plot(fit_data$t, fit_data$Y, type = "l", xlab = "Time (hours)",
     ylab = "Stormwater", main = "Part 2.2 data")
dev.off()

# =========================================================================
# QUESTION 2.1 -- Linear baseline (ignoring the overflow structure)
# =========================================================================
# The assignment asks us to first try a plain linear reservoir model (as
# in Part 2.1) and comment on whether it is good enough. We reuse the
# same n=2 (3-state) cascade from Part 2.1 so the comparison with the
# overflow model below is like-for-like.

baseline <- ctsmTMB$new()
baseline$setModelname("Part22_linear_baseline_3_states")
baseline$addSystem(
  dX1 ~ (A * U - (2 / K) * X1) * dt + sigma * dw1,
  dX2 ~ ((2 / K) * X1 - (2 / K) * X2) * dt + sigma * dw2,
  dX3 ~ ((2 / K) * X2) * dt + sigma * dw3
)
baseline$addObs(Y ~ X3)
baseline$setVariance(Y ~ sigma_obs^2)
baseline$addInput(U)
baseline$setParameter(
  A         = c(initial = 1,   lower = 1e-5,  upper = 50),
  K         = c(initial = 1,   lower = 1e-10, upper = 50),
  sigma     = c(initial = 0.5, lower = 1e-4,  upper = 20),
  sigma_obs = c(initial = 0.5, lower = 0.05,  upper = 20)
)
baseline$setInitialState(list(mean = c(X1 = 0, X2 = 0, X3 = 0), cov = 0.1 * diag(3)))

baseline_fit <- baseline$estimate(data = fit_data, method = "ekf", compile = TRUE)
log_summary("Linear baseline, 3 states, ignoring overflow (Question 2.1)", baseline_fit)
cat("Linear baseline NLL:", baseline_fit$nll, "\n")

png("latex/Images/part-2/part22_linear_residuals.png", width = 900, height = 700)
plot(baseline_fit)
dev.off()

# predict()'s $observations / $states are plain matrices with named
# columns (not lists/data frames), hence the [, "colname"] indexing below.
pred0 <- baseline$predict(data = fit_data, k.ahead = 1e6, method = "ekf")
png("latex/Images/part-2/part22_linear_sim_vs_obs.png", width = 700, height = 500)
plot(fit_data$t, fit_data$Y, type = "l", col = "black",
     xlab = "Time (hours)", ylab = "Stormwater",
     main = "Linear baseline vs. observed (Question 2.1)")
lines(pred0$observations[, "t.j"], pred0$observations[, "Y"], col = "red")
legend("topright", legend = c("Observed", "Linear model"),
       col = c("black", "red"), lty = 1)
dev.off()

# =========================================================================
# QUESTION 2.2 -- Non-linear model with a sigmoid-gated overflow branch
# =========================================================================
# sigma and sigma_obs are estimated on the log scale (via setAlgebraics)
# and back-transformed, which keeps them positive without needing a hard
# lower-bound constraint during optimisation.

model <- ctsmTMB$new()
model$setModelname("Non_linear_rainfall_overflow_3_states")
model$addSystem(
  dX1 ~ (A * U - (2 / K) * X1) * dt + sigma * dw1,
  dX2 ~ ((2 / K) * X1 - (2 / K) * X2 -
           (2 / K_overflow) * (X2 * (1 / (1 + exp(-alpha * (X2 - beta)))))) * dt + sigma * dw2,
  dX3 ~ ((2 / K_overflow) * (X2 * (1 / (1 + exp(-alpha * (X2 - beta)))))) * dt + sigma * dw3
)
model$addObs(Y ~ X3)
model$setVariance(Y ~ sigma_obs^2)
model$setAlgebraics(
  sigma     ~ exp(logsigma),
  sigma_obs ~ exp(logsigma_obs)
)
model$addInput(U)
model$setParameter(
  A            = c(initial = 1, lower = 1e-5,  upper = 50),
  logsigma     = log(c(initial = 1, lower = 1e-10, upper = 30)),
  K            = c(initial = 1, lower = 1e-10, upper = 50),
  K_overflow   = c(initial = 1, lower = 1e-10, upper = 50),
  alpha        = c(initial = 1, lower = 0,     upper = 50),
  beta         = c(initial = 4, lower = 0,     upper = 50),
  logsigma_obs = log(c(initial = 1, lower = 1e-10, upper = 30))
)
model$setInitialState(list(mean = c(X1 = 0, X2 = 0, X3 = 0), cov = 0.1 * diag(3)))

ov_fit <- model$estimate(data = fit_data, method = "ekf", compile = TRUE)
log_summary("3-state overflow model (Question 2.2)", ov_fit)
cat("Overflow model NLL:", ov_fit$nll, "\n")

# Correlation matrix of the estimated parameters (Question 2.3)
print(cov2cor(ov_fit$cov.fixed))

# =========================================================================
# QUESTION 2.4 -- Validation: residuals, simulated vs. observed, and the
# fitted overflow gate
# =========================================================================

png("latex/Images/part-2/part22_overflow_residuals.png", width = 900, height = 700)
plot(ov_fit)
dev.off()

pred <- model$predict(data = fit_data, k.ahead = 1e6, method = "ekf")

png("latex/Images/part-2/part22_sim_vs_obs.png", width = 700, height = 500)
plot(fit_data$t, fit_data$Y, type = "l", col = "black",
     xlab = "Time (hours)", ylab = "Stormwater",
     main = "Simulated vs. observed (Part 2.2)")
lines(pred$observations[, "t.j"], pred$observations[, "Y"], col = "red")
legend("topright", legend = c("Observed", "Model"),
       col = c("black", "red"), lty = 1)
dev.off()

alpha_hat <- ov_fit$par.fixed["alpha"]
beta_hat  <- ov_fit$par.fixed["beta"]
x2_states <- pred$states[, "X2"]
x_grid <- seq(0, max(x2_states, beta_hat * 2, na.rm = TRUE), length.out = 200)
q_grid <- 1 / (1 + exp(-alpha_hat * (x_grid - beta_hat)))

png("latex/Images/part-2/part22_sigmoid_gate.png", width = 700, height = 500)
plot(x_grid, q_grid, type = "l", xlab = expression(X[2]), ylab = expression(q(X[2])),
     main = "Fitted overflow gate")
abline(v = beta_hat, lty = 2)
dev.off()

cat("\nFinished: results written to r_output/part22_summary.txt,",
    "figures to latex/Images/part-2/.\n")
