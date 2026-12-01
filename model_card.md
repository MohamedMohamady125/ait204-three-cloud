# Model Card: Linear Regression Demo

## Model details
- **Type:** Univariate linear regression, `ŷ = w·x + b`, implemented as `torch.nn.Linear(1, 1)`.
- **Training:** Mini-batch stochastic gradient descent (`torch.optim.SGD`) minimizing mean squared error. Hyperparameters (learning rate, batch size, epochs) are chosen per run by the user.
- **Developed for:** CST-435 (Search Engines and Data Mining), as an interactive teaching demo of gradient descent behavior under different noise and learning-rate settings.

## Intended use
Show a non-technical audience how training converges or diverges, and how noise in the data limits achievable accuracy. It is a pedagogical tool, not a production forecasting model.

## Training data
Fully synthetic. Each dataset is generated from a known linear function `y = slope·x + intercept + N(0, noise)` with x uniform on [-10, 10] and at least 500 points. Generation is deterministic from the parameters and seed stored in the Supabase `datasets` table, so every run is reproducible.

## Evaluation
Metrics (MSE, MAE, R²) are computed in the FastAPI service on a held-out 20% test split that the model never trains on, then persisted to the `runs` table. The Streamlit app displays these stored values; it never recomputes them.

## Limitations
- The model can only represent straight lines. Any curvature, interaction, or regime change in real data is invisible to it.
- The synthetic data satisfies every textbook assumption (linearity, independent Gaussian noise, no outliers). Real-world data rarely does, so performance here says nothing about performance on real data.
- R² is reported on data drawn from the same distribution as training. It does not guarantee accuracy outside the sampled x range [-10, 10]; extrapolation is unreliable.
- A high learning rate makes gradient descent diverge; such runs are recorded with status `diverged` and carry no usable weights.

## Ethical considerations
Every run, including failed and diverged runs, is stored in the run-history table. Nothing is cherry-picked: the client sees the full record of what was tried and what failed.
