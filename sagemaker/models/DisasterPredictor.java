/**
 * LifeGuard AI - Disaster Predictor (Java Implementation)
 * Enterprise ML solution for disaster prediction and risk assessment
 * Optimized for high-performance real-time prediction scenarios
 */

package sagemaker.models;

import java.util.*;
import java.time.LocalDateTime;
import java.util.concurrent.CompletableFuture;

public class DisasterPredictor {
    
    private static final String REGION = "ap-south-1";
    
    // Indian disaster types and risk thresholds
    private static final List<String> DISASTER_TYPES = Arrays.asList(
        "cyclone", "flood", "drought", "earthquake", 
        "landslide", "heatwave", "coldwave", "thunderstorm"
    );
    
    private static final Map<String, Double> RISK_THRESHOLDS = Map.of(
        "minimal", 0.1, "low", 0.3, "moderate", 0.5, 
        "high", 0.7, "critical", 0.9
    );
    
    // Regional vulnerability factors for India
    private static final Map<String, Map<String, Double>> REGIONAL_FACTORS = Map.of(
        "coastal", Map.of("cyclone", 1.5, "flood", 1.2, "earthquake", 0.8),
        "himalayan", Map.of("earthquake", 1.8, "landslide", 1.6, "coldwave", 1.4),
        "gangetic_plain", Map.of("flood", 1.7, "drought", 0.9, "heatwave", 1.2),
        "western_ghats", Map.of("landslide", 1.5, "flood", 1.3, "drought", 0.7),
        "deccan_plateau", Map.of("drought", 1.4, "heatwave", 1.3, "earthquake", 1.1)
    );
    
    // Simple ML model simulation
    private boolean modelsInitialized = false;
    
    public DisasterPredictor() {
        initializeModels();
    }
    
    /**
     * Initialize ML models (simplified version without external dependencies)
     */
    private void initializeModels() {
        // Simulate model initialization
        this.modelsInitialized = true;
    }
    
    /**
     * Prepare weather features with Indian climate considerations
     */
    public double[] prepareWeatherFeatures(Map<String, Object> weatherData) {
        List<Double> features = new ArrayList<>();
        
        // Basic weather parameters
        double temperature = getDoubleValue(weatherData, "temperature", 25.0);
        double humidity = getDoubleValue(weatherData, "humidity", 50.0);
        double pressure = getDoubleValue(weatherData, "pressure", 1013.0);
        double windSpeed = getDoubleValue(weatherData, "wind_speed", 0.0);
        double rainfall24h = getDoubleValue(weatherData, "rainfall_24h", 0.0);
        double rainfall7d = getDoubleValue(weatherData, "rainfall_7d", 0.0);
        
        features.addAll(Arrays.asList(temperature, humidity, pressure, windSpeed, rainfall24h, rainfall7d));
        
        // Derived features for Indian climate patterns
        double heatIndex = calculateHeatIndex(temperature, humidity);
        double monsoonIntensity = rainfall24h / 24.0;
        double pressureTrend = getDoubleValue(weatherData, "pressure_trend", 0.0);
        
        features.addAll(Arrays.asList(heatIndex, monsoonIntensity, pressureTrend));
        
        // Seasonal factors
        LocalDateTime now = LocalDateTime.now();
        int month = now.getMonthValue();
        double isMonsoon = Arrays.asList(6, 7, 8, 9).contains(month) ? 1.0 : 0.0;
        double isWinter = Arrays.asList(12, 1, 2).contains(month) ? 1.0 : 0.0;
        double isSummer = Arrays.asList(3, 4, 5).contains(month) ? 1.0 : 0.0;
        
        features.addAll(Arrays.asList(isMonsoon, isWinter, isSummer));
        
        return features.stream().mapToDouble(Double::doubleValue).toArray();
    }
    
    /**
     * Process satellite data for disaster prediction
     */
    public double[] processSatelliteData(Map<String, Object> satelliteData) {
        List<Double> features = new ArrayList<>();
        
        // Basic satellite parameters
        double cloudCover = getDoubleValue(satelliteData, "cloud_cover_percentage", 0.0);
        double cloudTopTemp = getDoubleValue(satelliteData, "cloud_top_temperature", 0.0);
        double ndvi = getDoubleValue(satelliteData, "ndvi", 0.0);
        double landSurfaceTemp = getDoubleValue(satelliteData, "land_surface_temperature", 0.0);
        double soilMoisture = getDoubleValue(satelliteData, "soil_moisture", 0.0);
        double seaSurfaceTemp = getDoubleValue(satelliteData, "sea_surface_temperature", 0.0);
        
        features.addAll(Arrays.asList(cloudCover, cloudTopTemp, ndvi, landSurfaceTemp, soilMoisture, seaSurfaceTemp));
        
        // Derived satellite features for Indian conditions
        double vegetationStress = ndvi < 0.3 ? 1.0 : 0.0;  // Drought indicator
        double cloudDevelopment = cloudTopTemp < -40 ? 1.0 : 0.0;  // Severe weather
        double thermalAnomaly = Math.abs(landSurfaceTemp - 25.0) / 25.0;  // Temperature anomaly
        
        features.addAll(Arrays.asList(vegetationStress, cloudDevelopment, thermalAnomaly));
        
        return features.stream().mapToDouble(Double::doubleValue).toArray();
    }
    
    /**
     * Main disaster risk prediction method
     */
    public CompletableFuture<DisasterPrediction> predictDisasterRisk(
            Map<String, Object> weatherData,
            Map<String, Object> satelliteData,
            Map<String, Double> location) {
        
        return CompletableFuture.supplyAsync(() -> {
            try {
                // Prepare feature vectors
                double[] weatherFeatures = prepareWeatherFeatures(weatherData);
                double[] satelliteFeatures = processSatelliteData(satelliteData);
                
                // Historical and geographical features
                double[] historicalFeatures = prepareHistoricalFeatures(location);
                
                // Combine all features
                double[] allFeatures = combineFeatures(weatherFeatures, satelliteFeatures, historicalFeatures);
                
                // Simulate ML prediction (simplified without external ML libraries)
                String disasterType;
                double riskScore;
                double confidence;
                
                if (modelsInitialized) {
                    // Simulate ensemble prediction
                    DisasterFallback prediction = simulateMLPrediction(weatherData, satelliteData, location);
                    disasterType = prediction.getDisasterType();
                    riskScore = prediction.getRiskScore();
                    confidence = prediction.getConfidence();
                } else {
                    // Fallback prediction
                    DisasterFallback fallback = fallbackPrediction(weatherData, satelliteData, location);
                    disasterType = fallback.getDisasterType();
                    riskScore = fallback.getRiskScore();
                    confidence = fallback.getConfidence();
                }
                
                // Apply regional adjustments
                double adjustedRisk = applyRegionalAdjustments(riskScore, disasterType, location);
                String riskLevel = classifyRiskLevel(adjustedRisk);
                
                // Analyze contributing factors
                Map<String, Double> weatherFactors = analyzeWeatherFactors(weatherData);
                Map<String, Double> satelliteFactors = analyzeSatelliteFactors(satelliteData);
                
                return new DisasterPrediction(
                    riskLevel,
                    adjustedRisk,
                    disasterType,
                    location,
                    LocalDateTime.now(),
                    confidence,
                    weatherFactors,
                    satelliteFactors
                );
                
            } catch (Exception e) {
                return getDefaultPrediction(location, e);
            }
        });
    }
    
    // Helper methods
    private double calculateHeatIndex(double tempC, double humidity) {
        if (tempC < 27) return tempC;
        
        double tempF = tempC * 1.8 + 32;
        double hi = -42.379 + 2.04901523 * tempF + 10.14333127 * humidity -
                   0.22475541 * tempF * humidity - 6.83783e-3 * Math.pow(tempF, 2) -
                   5.481717e-2 * Math.pow(humidity, 2) + 1.22874e-3 * Math.pow(tempF, 2) * humidity +
                   8.5282e-4 * tempF * Math.pow(humidity, 2) - 1.99e-6 * Math.pow(tempF, 2) * Math.pow(humidity, 2);
        
        return (hi - 32) / 1.8;  // Convert back to Celsius
    }
    
    private double[] prepareHistoricalFeatures(Map<String, Double> location) {
        double lat = location.get("latitude");
        double lon = location.get("longitude");
        
        // Historical disaster frequency (placeholder - would query actual database)
        double historicalFrequency = getHistoricalFrequency(lat, lon);
        
        // Seasonal risk factor
        double seasonalRisk = getSeasonalRisk(LocalDateTime.now().getMonthValue());
        
        // Regional vulnerability factor
        double regionalFactor = getRegionalFactor(location);
        
        return new double[]{historicalFrequency, seasonalRisk, regionalFactor};
    }
    
    private double[] combineFeatures(double[] weatherFeatures, double[] satelliteFeatures, double[] historicalFeatures) {
        double[] combined = new double[weatherFeatures.length + satelliteFeatures.length + historicalFeatures.length];
        
        System.arraycopy(weatherFeatures, 0, combined, 0, weatherFeatures.length);
        System.arraycopy(satelliteFeatures, 0, combined, weatherFeatures.length, satelliteFeatures.length);
        System.arraycopy(historicalFeatures, 0, combined, weatherFeatures.length + satelliteFeatures.length, historicalFeatures.length);
        
        return combined;
    }
    
    private double calculatePredictionConfidence(double[] weatherProbs, double[] ensembleProbs) {
        double weatherConfidence = Arrays.stream(weatherProbs).max().orElse(0.0);
        double ensembleConfidence = Arrays.stream(ensembleProbs).max().orElse(0.0);
        
        // Calculate agreement between models
        double agreement = 1.0 - Math.abs(weatherConfidence - ensembleConfidence);
        
        return Math.min((weatherConfidence + ensembleConfidence) / 2.0 * agreement, 0.95);
    }
    
    private DisasterFallback simulateMLPrediction(Map<String, Object> weatherData,
                                                Map<String, Object> satelliteData,
                                                Map<String, Double> location) {
        // Simulate ML prediction with more sophisticated logic
        double temp = getDoubleValue(weatherData, "temperature", 25.0);
        double rainfall = getDoubleValue(weatherData, "rainfall_24h", 0.0);
        double windSpeed = getDoubleValue(weatherData, "wind_speed", 0.0);
        double pressure = getDoubleValue(weatherData, "pressure", 1013.0);
        double humidity = getDoubleValue(weatherData, "humidity", 50.0);
        
        // Calculate composite risk score
        double tempRisk = Math.max(0, (temp - 35) / 15.0);
        double rainfallRisk = Math.min(rainfall / 150.0, 1.0);
        double windRisk = Math.min(windSpeed / 120.0, 1.0);
        double pressureRisk = Math.max(0, (1013 - pressure) / 50.0);
        
        double compositeRisk = (tempRisk + rainfallRisk + windRisk + pressureRisk) / 4.0;
        
        // Determine disaster type based on dominant factors
        String disasterType;
        if (windSpeed > 60 && pressure < 990) {
            disasterType = "cyclone";
            compositeRisk = Math.max(compositeRisk, 0.8);
        } else if (rainfall > 100) {
            disasterType = "flood";
            compositeRisk = Math.max(compositeRisk, 0.7);
        } else if (temp > 40) {
            disasterType = "heatwave";
            compositeRisk = Math.max(compositeRisk, 0.6);
        } else if (rainfall < 1 && temp > 35) {
            disasterType = "drought";
            compositeRisk = Math.max(compositeRisk, 0.5);
        } else {
            disasterType = "thunderstorm";
        }
        
        return new DisasterFallback(disasterType, Math.min(compositeRisk, 1.0), 0.8);
    }
    
    private DisasterFallback fallbackPrediction(Map<String, Object> weatherData,
                                              Map<String, Object> satelliteData,
                                              Map<String, Double> location) {
        
        double temp = getDoubleValue(weatherData, "temperature", 25.0);
        double rainfall = getDoubleValue(weatherData, "rainfall_24h", 0.0);
        double windSpeed = getDoubleValue(weatherData, "wind_speed", 0.0);
        double pressure = getDoubleValue(weatherData, "pressure", 1013.0);
        
        String disasterType;
        double riskScore;
        
        if (windSpeed > 60 && pressure < 990) {
            disasterType = "cyclone";
            riskScore = 0.8;
        } else if (rainfall > 100) {
            disasterType = "flood";
            riskScore = 0.7;
        } else if (temp > 40) {
            disasterType = "heatwave";
            riskScore = 0.6;
        } else if (rainfall < 1 && temp > 35) {
            disasterType = "drought";
            riskScore = 0.5;
        } else {
            disasterType = "thunderstorm";
            riskScore = 0.3;
        }
        
        return new DisasterFallback(disasterType, riskScore, 0.6);
    }
    
    private double applyRegionalAdjustments(double riskScore, String disasterType, Map<String, Double> location) {
        String region = determineRegion(location);
        Map<String, Double> regionFactors = REGIONAL_FACTORS.get(region);
        
        if (regionFactors != null && regionFactors.containsKey(disasterType)) {
            double adjustment = regionFactors.get(disasterType);
            return Math.min(riskScore * adjustment, 1.0);
        }
        
        return riskScore;
    }
    
    private String determineRegion(Map<String, Double> location) {
        double lat = location.get("latitude");
        double lon = location.get("longitude");
        
        // Simplified regional classification for India
        if (lat < 15 && (lon < 77 || lon > 80)) return "coastal";
        else if (lat > 28) return "himalayan";
        else if (lat > 22 && lat < 28 && lon > 75 && lon < 88) return "gangetic_plain";
        else if (lon < 77 && lat > 10 && lat < 20) return "western_ghats";
        else return "deccan_plateau";
    }
    
    private String classifyRiskLevel(double riskScore) {
        return RISK_THRESHOLDS.entrySet().stream()
            .filter(entry -> riskScore >= entry.getValue())
            .max(Map.Entry.comparingByValue())
            .map(Map.Entry::getKey)
            .orElse("minimal");
    }
    
    private Map<String, Double> analyzeWeatherFactors(Map<String, Object> weatherData) {
        Map<String, Double> factors = new HashMap<>();
        
        double temp = getDoubleValue(weatherData, "temperature", 25.0);
        double rainfall = getDoubleValue(weatherData, "rainfall_24h", 0.0);
        double windSpeed = getDoubleValue(weatherData, "wind_speed", 0.0);
        double pressure = getDoubleValue(weatherData, "pressure", 1013.0);
        
        factors.put("temperature_risk", Math.max(0, temp - 35) / 10.0);
        factors.put("rainfall_risk", Math.min(rainfall / 100.0, 1.0));
        factors.put("wind_risk", Math.min(windSpeed / 100.0, 1.0));
        factors.put("pressure_risk", Math.max(0, (1013 - pressure) / 50.0));
        
        return factors;
    }
    
    private Map<String, Double> analyzeSatelliteFactors(Map<String, Object> satelliteData) {
        Map<String, Double> factors = new HashMap<>();
        
        double cloudCover = getDoubleValue(satelliteData, "cloud_cover_percentage", 0.0);
        double ndvi = getDoubleValue(satelliteData, "ndvi", 0.5);
        double landTemp = getDoubleValue(satelliteData, "land_surface_temperature", 25.0);
        
        factors.put("cloud_risk", cloudCover / 100.0);
        factors.put("vegetation_stress", Math.max(0, (0.5 - ndvi) / 0.5));
        factors.put("thermal_anomaly", Math.abs(landTemp - 25.0) / 25.0);
        
        return factors;
    }
    
    private double getHistoricalFrequency(double lat, double lon) {
        // Placeholder - would query historical disaster database
        return 0.3; // Default frequency
    }
    
    private double getSeasonalRisk(int month) {
        Map<Integer, Double> seasonalFactors = new HashMap<>();
        seasonalFactors.put(1, 0.3); seasonalFactors.put(2, 0.3); seasonalFactors.put(3, 0.5);
        seasonalFactors.put(4, 0.7); seasonalFactors.put(5, 0.8); seasonalFactors.put(6, 0.9);
        seasonalFactors.put(7, 1.0); seasonalFactors.put(8, 1.0); seasonalFactors.put(9, 0.9);
        seasonalFactors.put(10, 0.7); seasonalFactors.put(11, 0.5); seasonalFactors.put(12, 0.3);
        return seasonalFactors.getOrDefault(month, 0.5);
    }
    
    private double getRegionalFactor(Map<String, Double> location) {
        String region = determineRegion(location);
        return 1.0; // Placeholder
    }
    
    private double getDoubleValue(Map<String, Object> data, String key, double defaultValue) {
        Object value = data.get(key);
        if (value instanceof Number) {
            return ((Number) value).doubleValue();
        }
        return defaultValue;
    }
    
    private DisasterPrediction getDefaultPrediction(Map<String, Double> location, Exception error) {
        return new DisasterPrediction(
            "minimal", 0.1, "none", location, LocalDateTime.now(), 0.1,
            new HashMap<>(), new HashMap<>(), 
            "Fallback prediction: " + error.getMessage()
        );
    }
    
    // Data classes
    static class DisasterPrediction {
        private final String riskLevel;
        private final double riskScore;
        private final String disasterType;
        private final Map<String, Double> location;
        private final LocalDateTime timestamp;
        private final double confidence;
        private final Map<String, Double> weatherFactors;
        private final Map<String, Double> satelliteFactors;
        private final String error;
        
        public DisasterPrediction(String riskLevel, double riskScore, String disasterType,
                                Map<String, Double> location, LocalDateTime timestamp,
                                double confidence, Map<String, Double> weatherFactors,
                                Map<String, Double> satelliteFactors) {
            this(riskLevel, riskScore, disasterType, location, timestamp,
                 confidence, weatherFactors, satelliteFactors, null);
        }
        
        public DisasterPrediction(String riskLevel, double riskScore, String disasterType,
                                Map<String, Double> location, LocalDateTime timestamp,
                                double confidence, Map<String, Double> weatherFactors,
                                Map<String, Double> satelliteFactors, String error) {
            this.riskLevel = riskLevel;
            this.riskScore = riskScore;
            this.disasterType = disasterType;
            this.location = location;
            this.timestamp = timestamp;
            this.confidence = confidence;
            this.weatherFactors = weatherFactors;
            this.satelliteFactors = satelliteFactors;
            this.error = error;
        }
        
        // Getters
        public String getRiskLevel() { return riskLevel; }
        public double getRiskScore() { return riskScore; }
        public String getDisasterType() { return disasterType; }
        public Map<String, Double> getLocation() { return location; }
        public LocalDateTime getTimestamp() { return timestamp; }
        public double getConfidence() { return confidence; }
        public Map<String, Double> getWeatherFactors() { return weatherFactors; }
        public Map<String, Double> getSatelliteFactors() { return satelliteFactors; }
        public String getError() { return error; }
    }
    
    static class DisasterFallback {
        private final String disasterType;
        private final double riskScore;
        private final double confidence;
        
        public DisasterFallback(String disasterType, double riskScore, double confidence) {
            this.disasterType = disasterType;
            this.riskScore = riskScore;
            this.confidence = confidence;
        }
        
        public String getDisasterType() { return disasterType; }
        public double getRiskScore() { return riskScore; }
        public double getConfidence() { return confidence; }
    }
}