# LifeGuard AI - Disaster Predictor Model (R Implementation)
# Statistical analysis and time series forecasting for disaster prediction
# Optimized for Indian meteorological data patterns

library(randomForest)
library(xgboost)
library(forecast)
library(tseries)
library(dplyr)
library(lubridate)
library(jsonlite)
library(aws.s3)

# Disaster Predictor Class
DisasterPredictorR <- setRefClass("DisasterPredictorR",
  fields = list(
    region = "character",
    disaster_types = "character",
    risk_thresholds = "list",
    weather_model = "ANY",
    time_series_model = "ANY"
  ),
  
  methods = list(
    initialize = function(region = "ap-south-1") {
      .self$region <- region
      .self$disaster_types <- c('cyclone', 'flood', 'drought', 'earthquake', 
                               'landslide', 'heatwave', 'coldwave', 'thunderstorm')
      .self$risk_thresholds <- list(
        minimal = 0.1, low = 0.3, moderate = 0.5, 
        high = 0.7, critical = 0.9
      )
    },
    
    # Prepare weather features with Indian climate considerations
    prepare_weather_features = function(weather_data) {
      features <- c(
        weather_data$temperature %||% 25,
        weather_data$humidity %||% 50,
        weather_data$pressure %||% 1013,
        weather_data$wind_speed %||% 0,
        weather_data$rainfall_24h %||% 0,
        weather_data$rainfall_7d %||% 0
      )
      
      # Indian climate-specific features
      temp <- weather_data$temperature %||% 25
      humidity <- weather_data$humidity %||% 50
      
      # Heat index calculation for Indian conditions
      heat_index <- calculate_heat_index(temp, humidity)
      features <- c(features, heat_index)
      
      # Monsoon intensity indicator
      rainfall_intensity <- (weather_data$rainfall_24h %||% 0) / 24.0
      features <- c(features, rainfall_intensity)
      
      # Seasonal factors for India
      month <- as.numeric(format(Sys.Date(), "%m"))
      is_monsoon <- ifelse(month %in% c(6, 7, 8, 9), 1, 0)
      is_winter <- ifelse(month %in% c(12, 1, 2), 1, 0)
      is_summer <- ifelse(month %in% c(3, 4, 5), 1, 0)
      
      features <- c(features, is_monsoon, is_winter, is_summer)
      
      return(matrix(features, nrow = 1))
    },
    
    # Time series analysis for cyclone prediction
    analyze_cyclone_patterns = function(historical_data) {
      # Convert to time series
      ts_data <- ts(historical_data$cyclone_intensity, 
                   frequency = 365.25, 
                   start = c(2010, 1))
      
      # Seasonal decomposition
      decomp <- stl(ts_data, s.window = "periodic")
      
      # ARIMA modeling for cyclone prediction
      arima_model <- auto.arima(ts_data)
      
      # Forecast next 30 days
      forecast_result <- forecast(arima_model, h = 30)
      
      return(list(
        model = arima_model,
        forecast = forecast_result,
        seasonal_component = decomp$time.series[, "seasonal"],
        trend_component = decomp$time.series[, "trend"]
      ))
    },
    
    # Statistical analysis of monsoon patterns
    analyze_monsoon_patterns = function(rainfall_data, temperature_data) {
      # Combine rainfall and temperature data
      monsoon_df <- data.frame(
        date = as.Date(rainfall_data$date),
        rainfall = rainfall_data$amount,
        temperature = temperature_data$value
      )
      
      # Add monsoon season indicator
      monsoon_df$month <- month(monsoon_df$date)
      monsoon_df$is_monsoon <- ifelse(monsoon_df$month %in% c(6, 7, 8, 9), 1, 0)
      
      # Statistical tests for monsoon onset prediction
      # Mann-Kendall test for trend
      mk_test <- MannKendall(monsoon_df$rainfall[monsoon_df$is_monsoon == 1])
      
      # Correlation analysis
      correlation <- cor(monsoon_df$rainfall, monsoon_df$temperature, 
                        use = "complete.obs")
      
      # Regression model for monsoon intensity
      monsoon_model <- lm(rainfall ~ temperature + month + I(month^2), 
                         data = monsoon_df[monsoon_df$is_monsoon == 1, ])
      
      return(list(
        trend_test = mk_test,
        temp_rainfall_correlation = correlation,
        intensity_model = monsoon_model,
        model_summary = summary(monsoon_model)
      ))
    },
    
    # Earthquake risk assessment using statistical methods
    assess_earthquake_risk = function(seismic_data, geological_data) {
      # Gutenberg-Richter law analysis
      magnitudes <- seismic_data$magnitude[seismic_data$magnitude > 3.0]
      
      # Calculate b-value (seismic activity indicator)
      log_counts <- log10(table(cut(magnitudes, breaks = seq(3, 8, 0.1))))
      magnitude_bins <- as.numeric(names(log_counts))
      
      # Linear regression for b-value
      b_value_model <- lm(log_counts ~ magnitude_bins)
      b_value <- -coef(b_value_model)[2]
      
      # Poisson process for earthquake occurrence
      time_intervals <- diff(as.numeric(seismic_data$timestamp))
      lambda <- 1 / mean(time_intervals, na.rm = TRUE)  # Rate parameter
      
      # Probability of earthquake in next 30 days
      prob_30_days <- 1 - exp(-lambda * 30)
      
      return(list(
        b_value = b_value,
        occurrence_rate = lambda,
        probability_30_days = prob_30_days,
        risk_level = classify_earthquake_risk(b_value, lambda)
      ))
    },
    
    # Drought prediction using Palmer Drought Severity Index
    calculate_drought_index = function(precipitation_data, temperature_data, 
                                     soil_data) {
      # Simplified Palmer Drought Severity Index calculation
      n_months <- length(precipitation_data)
      pdsi <- numeric(n_months)
      
      for (i in 1:n_months) {
        # Potential evapotranspiration (simplified Thornthwaite method)
        pet <- calculate_pet(temperature_data[i])
        
        # Water balance
        precip <- precipitation_data[i]
        soil_moisture <- soil_data$moisture[i] %||% 50
        
        # PDSI calculation (simplified)
        water_balance <- precip - pet
        pdsi[i] <- water_balance / pet
      }
      
      # Classify drought severity
      drought_classification <- sapply(pdsi, function(x) {
        if (x <= -4.0) "extreme_drought"
        else if (x <= -3.0) "severe_drought"
        else if (x <= -2.0) "moderate_drought"
        else if (x <= -1.0) "mild_drought"
        else "normal"
      })
      
      return(list(
        pdsi_values = pdsi,
        current_pdsi = tail(pdsi, 1),
        drought_classification = tail(drought_classification, 1),
        trend = lm(pdsi ~ seq_along(pdsi))$coefficients[2]
      ))
    },
    
    # Ensemble prediction combining multiple models
    predict_disaster_ensemble = function(weather_data, satellite_data, 
                                       historical_data, location) {
      # Prepare features
      weather_features <- prepare_weather_features(weather_data)
      
      # Individual model predictions
      predictions <- list()
      
      # Weather-based prediction
      if (!is.null(.self$weather_model)) {
        weather_pred <- predict(.self$weather_model, weather_features)
        predictions$weather <- weather_pred
      }
      
      # Time series prediction for cyclones
      if (location$coastal && !is.null(.self$time_series_model)) {
        ts_pred <- forecast(.self$time_series_model, h = 7)
        predictions$time_series <- mean(ts_pred$mean)
      }
      
      # Statistical ensemble
      if (length(predictions) > 0) {
        ensemble_score <- mean(unlist(predictions), na.rm = TRUE)
      } else {
        ensemble_score <- fallback_prediction(weather_data, location)
      }
      
      # Classify risk level
      risk_level <- classify_risk_level(ensemble_score)
      
      # Determine disaster type
      disaster_type <- classify_disaster_type(weather_data, satellite_data, location)
      
      return(list(
        risk_level = risk_level,
        risk_score = ensemble_score,
        predicted_disaster_type = disaster_type,
        individual_predictions = predictions,
        location = location,
        prediction_timestamp = Sys.time(),
        confidence = calculate_confidence(predictions)
      ))
    },
    
    # Train Random Forest model
    train_model = function(training_data_path) {
      # Load training data
      training_data <- read.csv(training_data_path)
      
      # Prepare features and target
      feature_cols <- grep("^feature_", names(training_data), value = TRUE)
      X <- training_data[, feature_cols]
      y <- as.factor(training_data$disaster_occurred)
      
      # Split data
      set.seed(42)
      train_idx <- sample(nrow(X), 0.8 * nrow(X))
      X_train <- X[train_idx, ]
      X_test <- X[-train_idx, ]
      y_train <- y[train_idx]
      y_test <- y[-train_idx]
      
      # Train Random Forest
      .self$weather_model <- randomForest(X_train, y_train, 
                                         ntree = 500, 
                                         importance = TRUE)
      
      # Evaluate model
      predictions <- predict(.self$weather_model, X_test)
      accuracy <- sum(predictions == y_test) / length(y_test)
      
      # Variable importance
      importance_scores <- importance(.self$weather_model)
      
      return(list(
        model = .self$weather_model,
        accuracy = accuracy,
        importance = importance_scores,
        confusion_matrix = table(Predicted = predictions, Actual = y_test)
      ))
    }
  )
)

# Helper functions
calculate_heat_index <- function(temp_c, humidity) {
  # Convert to Fahrenheit for calculation
  temp_f <- temp_c * 9/5 + 32
  
  if (temp_f < 80) return(temp_c)
  
  # Heat index formula
  hi <- -42.379 + 2.04901523 * temp_f + 10.14333127 * humidity -
        0.22475541 * temp_f * humidity - 6.83783e-3 * temp_f^2 -
        5.481717e-2 * humidity^2 + 1.22874e-3 * temp_f^2 * humidity +
        8.5282e-4 * temp_f * humidity^2 - 1.99e-6 * temp_f^2 * humidity^2
  
  # Convert back to Celsius
  return((hi - 32) * 5/9)
}

calculate_pet <- function(temperature) {
  # Simplified Potential Evapotranspiration calculation
  # Thornthwaite method (simplified)
  if (temperature <= 0) return(0)
  
  heat_index <- (temperature / 5)^1.514
  pet <- 16 * (10 * temperature / heat_index)^0.5
  return(max(pet, 0))
}

classify_earthquake_risk <- function(b_value, lambda) {
  if (b_value < 0.8 && lambda > 0.1) return("high")
  else if (b_value < 1.0 && lambda > 0.05) return("moderate")
  else return("low")
}

classify_risk_level <- function(risk_score) {
  if (risk_score >= 0.9) return("critical")
  else if (risk_score >= 0.7) return("high")
  else if (risk_score >= 0.5) return("moderate")
  else if (risk_score >= 0.3) return("low")
  else return("minimal")
}

classify_disaster_type <- function(weather_data, satellite_data, location) {
  temp <- weather_data$temperature %||% 25
  rainfall <- weather_data$rainfall_24h %||% 0
  wind_speed <- weather_data$wind_speed %||% 0
  pressure <- weather_data$pressure %||% 1013
  
  if (wind_speed > 60 && pressure < 990 && location$coastal) return("cyclone")
  else if (rainfall > 100) return("flood")
  else if (temp > 40) return("heatwave")
  else if (rainfall < 1 && temp > 35) return("drought")
  else return("thunderstorm")
}

fallback_prediction <- function(weather_data, location) {
  # Simple rule-based fallback
  risk_factors <- c(
    ifelse(weather_data$temperature > 35, 0.3, 0.1),
    ifelse(weather_data$rainfall_24h > 50, 0.4, 0.1),
    ifelse(weather_data$wind_speed > 40, 0.5, 0.1),
    ifelse(location$coastal, 0.2, 0.1)
  )
  
  return(mean(risk_factors))
}

calculate_confidence <- function(predictions) {
  if (length(predictions) == 0) return(0.1)
  
  pred_values <- unlist(predictions)
  variance <- var(pred_values, na.rm = TRUE)
  
  # Higher variance = lower confidence
  confidence <- max(0.1, 1 - variance)
  return(min(confidence, 0.95))
}

# Null coalescing operator
`%||%` <- function(a, b) if (is.null(a) || is.na(a)) b else a

# Main execution function for SageMaker
main <- function() {
  # Initialize predictor
  predictor <- DisasterPredictorR$new()
  
  # Example usage
  weather_data <- list(
    temperature = 38,
    humidity = 75,
    pressure = 995,
    wind_speed = 45,
    rainfall_24h = 25,
    rainfall_7d = 150
  )
  
  satellite_data <- list(
    cloud_cover_percentage = 80,
    sea_surface_temperature = 29
  )
  
  location <- list(
    latitude = 19.0760,
    longitude = 72.8777,
    coastal = TRUE
  )
  
  # Make prediction
  result <- predictor$predict_disaster_ensemble(
    weather_data, satellite_data, list(), location
  )
  
  # Output as JSON
  cat(toJSON(result, pretty = TRUE))
}

# Run if called directly
if (!interactive()) {
  main()
}