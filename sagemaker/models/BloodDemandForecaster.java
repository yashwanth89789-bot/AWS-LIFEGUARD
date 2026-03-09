/**
 * LifeGuard AI - Blood Demand Forecaster (Java Implementation)
 * Enterprise ML solution for blood demand prediction and donor activation
 * Optimized for high-throughput disaster response scenarios
 */

package sagemaker.models;

import java.util.*;
import java.time.LocalDateTime;
import java.util.concurrent.CompletableFuture;
import java.util.stream.Collectors;

public class BloodDemandForecaster {
    
    private static final String REGION = "ap-south-1";
    
    // Indian blood type distribution
    private static final Map<String, Double> BLOOD_TYPE_DISTRIBUTION = Map.of(
        "O+", 0.35,  // Most common in India
        "B+", 0.32,
        "A+", 0.22,
        "AB+", 0.07,
        "O-", 0.02,  // Universal donor, rare
        "B-", 0.015,
        "A-", 0.01,
        "AB-", 0.005 // Rarest
    );
    
    // Disaster-specific demand multipliers
    private static final Map<String, Double> DISASTER_MULTIPLIERS = Map.of(
        "earthquake", 3.5,
        "cyclone", 2.8,
        "flood", 2.2,
        "landslide", 3.0,
        "explosion", 4.0,
        "fire", 2.5,
        "accident", 2.0,
        "heatwave", 1.3,
        "drought", 1.1
    );
    
    private final Random random;
    
    public BloodDemandForecaster() {
        this.random = new Random();
    }
    
    /**
     * Main forecasting method for blood demand prediction
     */
    public CompletableFuture<BloodDemandForecast> forecastBloodDemand(
            SeverityClassification severityClassification,
            PopulationData populationData,
            HospitalData hospitalData,
            HistoricalData historicalData,
            int forecastHours) {
        
        return CompletableFuture.supplyAsync(() -> {
            try {
                // Calculate base demand
                double totalDemand = calculateTotalDemand(
                    severityClassification, populationData, hospitalData
                );
                
                // Distribute by blood type
                Map<String, Integer> bloodTypeDemands = 
                    distributeByBloodType(totalDemand);
                
                // Generate hourly forecast
                List<HourlyDemand> hourlyForecast = 
                    generateHourlyForecast(totalDemand, forecastHours, 
                                         severityClassification);
                
                // Analyze supply gaps
                Map<String, SupplyGapAnalysis> supplyGaps = 
                    analyzeSupplyGaps(bloodTypeDemands, hospitalData);
                
                // Generate donor activation plan
                DonorActivationPlan activationPlan = 
                    generateDonorActivationPlan(supplyGaps, populationData, 
                                               historicalData);
                
                // Calculate confidence
                double confidence = calculateForecastConfidence(
                    severityClassification, historicalData
                );
                
                return new BloodDemandForecast(
                    (int) totalDemand,
                    bloodTypeDemands,
                    hourlyForecast,
                    supplyGaps,
                    activationPlan,
                    confidence,
                    forecastHours,
                    LocalDateTime.now(),
                    severityClassification.getDisasterContext(),
                    generateRecommendations(bloodTypeDemands, supplyGaps)
                );
                
            } catch (Exception e) {
                return getDefaultForecast(severityClassification);
            }
        });
    }
    
    /**
     * Calculate total blood demand based on severity and population
     */
    private double calculateTotalDemand(SeverityClassification severity,
                                      PopulationData population,
                                      HospitalData hospital) {
        
        // Base demand calculation
        String severityLevel = severity.getSeverityLevel();
        int affectedPopulation = severity.getImpactEstimates()
            .getEstimatedAffectedPopulation();
        
        // Severity multipliers
        Map<String, Double> severityMultipliers = Map.of(
            "minimal", 0.01,
            "low", 0.05,
            "moderate", 0.15,
            "high", 0.30,
            "critical", 0.50
        );
        
        double baseDemand = affectedPopulation * 
            severityMultipliers.getOrDefault(severityLevel, 0.15);
        
        // Disaster type adjustment
        String disasterType = severity.getDisasterContext().getDisasterType();
        double disasterMultiplier = DISASTER_MULTIPLIERS
            .getOrDefault(disasterType, 2.0);
        
        // Population density factor
        double densityFactor = Math.min(
            population.getPopulationDensity() / 1000.0, 3.0
        );
        
        // Infrastructure factor
        double infrastructureFactor = 1.0 / Math.max(
            hospital.getHospitalDensity(), 0.1
        );
        
        return Math.max(baseDemand * disasterMultiplier * 
                       densityFactor * infrastructureFactor, 10.0);
    }
    
    /**
     * Distribute total demand across blood types
     */
    private Map<String, Integer> distributeByBloodType(double totalDemand) {
        Map<String, Integer> distribution = new HashMap<>();
        
        BLOOD_TYPE_DISTRIBUTION.forEach((bloodType, percentage) -> {
            // Emergency usage adjustments
            double emergencyFactor = 1.0;
            if (bloodType.startsWith("O")) {  // Universal donors
                emergencyFactor = 1.3;
            } else if (bloodType.startsWith("AB")) {  // Universal recipients
                emergencyFactor = 0.8;
            }
            
            int demand = Math.max(1, 
                (int) (totalDemand * percentage * emergencyFactor));
            distribution.put(bloodType, demand);
        });
        
        return distribution;
    }
    
    /**
     * Generate hourly demand forecast
     */
    private List<HourlyDemand> generateHourlyForecast(double totalDemand,
                                                    int forecastHours,
                                                    SeverityClassification severity) {
        List<HourlyDemand> forecast = new ArrayList<>();
        String severityLevel = severity.getSeverityLevel();
        
        if (Arrays.asList("high", "critical").contains(severityLevel)) {
            // Immediate high demand pattern
            int peakHours = 6;
            int cumulativeDemand = 0;
            
            for (int hour = 0; hour < forecastHours; hour++) {
                double demandFactor;
                
                if (hour < peakHours) {
                    demandFactor = 0.4 - (hour * 0.05);  // 40% to 15%
                } else if (hour < 24) {
                    demandFactor = 0.15 - ((hour - peakHours) * 0.005);
                } else {
                    demandFactor = 0.05;  // Steady low demand
                }
                
                int hourlyDemand = Math.max(1, 
                    (int) (totalDemand * demandFactor));
                cumulativeDemand += hourlyDemand;
                
                forecast.add(new HourlyDemand(
                    hour,
                    LocalDateTime.now().plusHours(hour),
                    hourlyDemand,
                    cumulativeDemand
                ));
            }
        } else {
            // Distributed demand for lower severity
            int hourlyDemand = Math.max(1, (int) (totalDemand / forecastHours));
            int cumulative = 0;
            
            for (int hour = 0; hour < forecastHours; hour++) {
                cumulative += hourlyDemand;
                forecast.add(new HourlyDemand(
                    hour,
                    LocalDateTime.now().plusHours(hour),
                    hourlyDemand,
                    cumulative
                ));
            }
        }
        
        return forecast;
    }
    
    /**
     * Analyze supply gaps for each blood type
     */
    private Map<String, SupplyGapAnalysis> analyzeSupplyGaps(
            Map<String, Integer> demands, HospitalData hospitalData) {
        
        Map<String, SupplyGapAnalysis> gaps = new HashMap<>();
        Map<String, Integer> currentStock = hospitalData.getBloodTypeStock();
        
        demands.forEach((bloodType, demand) -> {
            int currentUnits = currentStock.getOrDefault(bloodType, 0);
            int gap = Math.max(demand - currentUnits, 0);
            double gapPercentage = demand > 0 ? (gap * 100.0 / demand) : 0;
            
            String priority;
            if (gap > demand * 0.8) priority = "critical";
            else if (gap > demand * 0.5) priority = "high";
            else if (gap > 0) priority = "moderate";
            else priority = "sufficient";
            
            gaps.put(bloodType, new SupplyGapAnalysis(
                currentUnits, demand, gap, gapPercentage, priority
            ));
        });
        
        return gaps;
    }
    
    /**
     * Generate donor activation plan
     */
    private DonorActivationPlan generateDonorActivationPlan(
            Map<String, SupplyGapAnalysis> supplyGaps,
            PopulationData populationData,
            HistoricalData historicalData) {
        
        int totalGap = supplyGaps.values().stream()
            .mapToInt(SupplyGapAnalysis::getSupplyGap)
            .sum();
        
        if (totalGap == 0) {
            return new DonorActivationPlan(false, 0, new HashMap<>(), 
                new HashMap<>(), 0.0, new ArrayList<>());
        }
        
        double responseRate = historicalData.getDonorResponseRate();
        int donorsNeeded = (int) (totalGap / responseRate);
        
        // Priority activation by blood type
        Map<String, BloodTypeActivation> priorityActivation = new HashMap<>();
        supplyGaps.entrySet().stream()
            .filter(entry -> entry.getValue().getSupplyGap() > 0)
            .forEach(entry -> {
                String bloodType = entry.getKey();
                SupplyGapAnalysis gap = entry.getValue();
                
                int donorsForType = (int) (gap.getSupplyGap() / responseRate);
                int targetRadius = gap.getPriority().equals("critical") ? 50 : 30;
                String urgency = gap.getPriority().equals("critical") ? 
                    "immediate" : "high";
                
                priorityActivation.put(bloodType, new BloodTypeActivation(
                    donorsForType, gap.getPriority(), targetRadius, urgency
                ));
            });
        
        // Timeline calculation
        Map<String, Integer> timeline = Map.of(
            "immediate", (int) priorityActivation.values().stream()
                .filter(p -> p.getPriority().equals("critical")).count(),
            "within_6_hours", (int) priorityActivation.values().stream()
                .filter(p -> p.getPriority().equals("high")).count(),
            "within_24_hours", (int) priorityActivation.values().stream()
                .filter(p -> p.getPriority().equals("moderate")).count()
        );
        
        return new DonorActivationPlan(
            true, donorsNeeded, priorityActivation, timeline, 
            responseRate, generateDonorIncentives(totalGap)
        );
    }
    
    /**
     * Calculate forecast confidence
     */
    private double calculateForecastConfidence(SeverityClassification severity,
                                             HistoricalData historical) {
        double baseConfidence = 0.7;
        double severityConfidence = severity.getConfidence();
        double dataQuality = Math.min(historical.getDataCompleteness(), 1.0);
        
        // Disaster type predictability
        String disasterType = severity.getDisasterContext().getDisasterType();
        Map<String, Double> predictability = Map.of(
            "earthquake", 0.6,
            "cyclone", 0.8,
            "flood", 0.7,
            "drought", 0.9,
            "heatwave", 0.8
        );
        
        double predictabilityFactor = predictability.getOrDefault(disasterType, 0.7);
        
        return Math.min(baseConfidence * severityConfidence * 
                       dataQuality * predictabilityFactor, 0.95);
    }
    
    /**
     * Generate donor incentives based on urgency
     */
    private List<String> generateDonorIncentives(int totalGap) {
        List<String> incentives = new ArrayList<>(Arrays.asList(
            "Health checkup vouchers", "Transportation reimbursement"
        ));
        
        if (totalGap > 100) {
            incentives.addAll(Arrays.asList(
                "Priority healthcare access", "Tax benefits certificate"
            ));
        }
        
        if (totalGap > 500) {
            incentives.addAll(Arrays.asList(
                "Cash incentive (₹500)", "Recognition certificate"
            ));
        }
        
        return incentives;
    }
    
    /**
     * Generate blood bank recommendations
     */
    private List<String> generateRecommendations(
            Map<String, Integer> demands,
            Map<String, SupplyGapAnalysis> gaps) {
        
        List<String> recommendations = new ArrayList<>();
        
        // Critical shortages
        List<String> criticalTypes = gaps.entrySet().stream()
            .filter(entry -> entry.getValue().getPriority().equals("critical"))
            .map(Map.Entry::getKey)
            .collect(Collectors.toList());
        
        if (!criticalTypes.isEmpty()) {
            recommendations.add("URGENT: Activate emergency donors for " + 
                String.join(", ", criticalTypes));
        }
        
        // High demand management
        long highDemandCount = demands.values().stream()
            .filter(demand -> demand > 50)
            .count();
        
        if (highDemandCount > 3) {
            recommendations.add(
                "Coordinate with nearby blood banks for resource sharing");
        }
        
        recommendations.addAll(Arrays.asList(
            "Schedule additional donation camps in the next 48 hours",
            "Ensure rapid testing protocols are in place for emergency donations"
        ));
        
        return recommendations;
    }
    
    /**
     * Default forecast for error cases
     */
    private BloodDemandForecast getDefaultForecast(SeverityClassification severity) {
        Map<String, Integer> defaultDemands = BLOOD_TYPE_DISTRIBUTION.keySet()
            .stream()
            .collect(Collectors.toMap(
                bloodType -> bloodType,
                bloodType -> 10
            ));
        
        return new BloodDemandForecast(
            100, defaultDemands, new ArrayList<>(), new HashMap<>(),
            new DonorActivationPlan(false, 0, new HashMap<>(), 
                new HashMap<>(), 0.0, new ArrayList<>()),
            0.1, 72, LocalDateTime.now(),
            severity.getDisasterContext(),
            Arrays.asList("Contact blood bank administrator for manual assessment")
        );
    }
    
    // Data classes
    static class BloodDemandForecast {
        private final int totalDemandUnits;
        private final Map<String, Integer> bloodTypeDemands;
        private final List<HourlyDemand> hourlyForecast;
        private final Map<String, SupplyGapAnalysis> supplyGaps;
        private final DonorActivationPlan activationPlan;
        private final double confidence;
        private final int forecastHours;
        private final LocalDateTime timestamp;
        private final DisasterContext disasterContext;
        private final List<String> recommendations;
        
        public BloodDemandForecast(int totalDemandUnits, 
                                 Map<String, Integer> bloodTypeDemands,
                                 List<HourlyDemand> hourlyForecast,
                                 Map<String, SupplyGapAnalysis> supplyGaps,
                                 DonorActivationPlan activationPlan,
                                 double confidence, int forecastHours,
                                 LocalDateTime timestamp,
                                 DisasterContext disasterContext,
                                 List<String> recommendations) {
            this.totalDemandUnits = totalDemandUnits;
            this.bloodTypeDemands = bloodTypeDemands;
            this.hourlyForecast = hourlyForecast;
            this.supplyGaps = supplyGaps;
            this.activationPlan = activationPlan;
            this.confidence = confidence;
            this.forecastHours = forecastHours;
            this.timestamp = timestamp;
            this.disasterContext = disasterContext;
            this.recommendations = recommendations;
        }
        
        // Getters
        public int getTotalDemandUnits() { return totalDemandUnits; }
        public Map<String, Integer> getBloodTypeDemands() { return bloodTypeDemands; }
        public List<HourlyDemand> getHourlyForecast() { return hourlyForecast; }
        public Map<String, SupplyGapAnalysis> getSupplyGaps() { return supplyGaps; }
        public DonorActivationPlan getActivationPlan() { return activationPlan; }
        public double getConfidence() { return confidence; }
        public int getForecastHours() { return forecastHours; }
        public LocalDateTime getTimestamp() { return timestamp; }
        public DisasterContext getDisasterContext() { return disasterContext; }
        public List<String> getRecommendations() { return recommendations; }
    }
    
    static class HourlyDemand {
        private final int hour;
        private final LocalDateTime timestamp;
        private final int demandUnits;
        private final int cumulativeDemand;
        
        public HourlyDemand(int hour, LocalDateTime timestamp, 
                           int demandUnits, int cumulativeDemand) {
            this.hour = hour;
            this.timestamp = timestamp;
            this.demandUnits = demandUnits;
            this.cumulativeDemand = cumulativeDemand;
        }
        
        // Getters
        public int getHour() { return hour; }
        public LocalDateTime getTimestamp() { return timestamp; }
        public int getDemandUnits() { return demandUnits; }
        public int getCumulativeDemand() { return cumulativeDemand; }
    }
    
    static class SupplyGapAnalysis {
        private final int currentStock;
        private final int predictedDemand;
        private final int supplyGap;
        private final double gapPercentage;
        private final String priority;
        
        public SupplyGapAnalysis(int currentStock, int predictedDemand,
                               int supplyGap, double gapPercentage, String priority) {
            this.currentStock = currentStock;
            this.predictedDemand = predictedDemand;
            this.supplyGap = supplyGap;
            this.gapPercentage = gapPercentage;
            this.priority = priority;
        }
        
        // Getters
        public int getCurrentStock() { return currentStock; }
        public int getPredictedDemand() { return predictedDemand; }
        public int getSupplyGap() { return supplyGap; }
        public double getGapPercentage() { return gapPercentage; }
        public String getPriority() { return priority; }
    }
    
    static class DonorActivationPlan {
        private final boolean activationNeeded;
        private final int totalDonorsNeeded;
        private final Map<String, BloodTypeActivation> bloodTypeSpecific;
        private final Map<String, Integer> activationTimeline;
        private final double estimatedResponseRate;
        private final List<String> recommendedIncentives;
        
        public DonorActivationPlan(boolean activationNeeded, int totalDonorsNeeded,
                                 Map<String, BloodTypeActivation> bloodTypeSpecific,
                                 Map<String, Integer> activationTimeline,
                                 double estimatedResponseRate,
                                 List<String> recommendedIncentives) {
            this.activationNeeded = activationNeeded;
            this.totalDonorsNeeded = totalDonorsNeeded;
            this.bloodTypeSpecific = bloodTypeSpecific;
            this.activationTimeline = activationTimeline;
            this.estimatedResponseRate = estimatedResponseRate;
            this.recommendedIncentives = recommendedIncentives;
        }
        
        // Getters
        public boolean isActivationNeeded() { return activationNeeded; }
        public int getTotalDonorsNeeded() { return totalDonorsNeeded; }
        public Map<String, BloodTypeActivation> getBloodTypeSpecific() { return bloodTypeSpecific; }
        public Map<String, Integer> getActivationTimeline() { return activationTimeline; }
        public double getEstimatedResponseRate() { return estimatedResponseRate; }
        public List<String> getRecommendedIncentives() { return recommendedIncentives; }
    }
    
    static class BloodTypeActivation {
        private final int donorsNeeded;
        private final String priority;
        private final int targetRadiusKm;
        private final String notificationUrgency;
        
        public BloodTypeActivation(int donorsNeeded, String priority,
                                 int targetRadiusKm, String notificationUrgency) {
            this.donorsNeeded = donorsNeeded;
            this.priority = priority;
            this.targetRadiusKm = targetRadiusKm;
            this.notificationUrgency = notificationUrgency;
        }
        
        // Getters
        public int getDonorsNeeded() { return donorsNeeded; }
        public String getPriority() { return priority; }
        public int getTargetRadiusKm() { return targetRadiusKm; }
        public String getNotificationUrgency() { return notificationUrgency; }
    }
    
    // Data classes for Java implementation
    class SeverityClassification {
        private final String severityLevel;
        private final double confidence;
        private final DisasterContext disasterContext;
        private final ImpactEstimates impactEstimates;
        
        public SeverityClassification(String severityLevel, double confidence, 
                                    DisasterContext disasterContext, ImpactEstimates impactEstimates) {
            this.severityLevel = severityLevel;
            this.confidence = confidence;
            this.disasterContext = disasterContext;
            this.impactEstimates = impactEstimates;
        }
        
        public String getSeverityLevel() { return severityLevel; }
        public double getConfidence() { return confidence; }
        public DisasterContext getDisasterContext() { return disasterContext; }
        public ImpactEstimates getImpactEstimates() { return impactEstimates; }
    }
    
    
    class ImpactEstimates {
        private final int estimatedAffectedPopulation;
        
        public ImpactEstimates(int estimatedAffectedPopulation) {
            this.estimatedAffectedPopulation = estimatedAffectedPopulation;
        }
        
        public int getEstimatedAffectedPopulation() { return estimatedAffectedPopulation; }
    }
    
    
    class HospitalData {
        private final double hospitalDensity;
        private final Map<String, Integer> bloodTypeStock;
        
        public HospitalData(double hospitalDensity, Map<String, Integer> bloodTypeStock) {
            this.hospitalDensity = hospitalDensity;
            this.bloodTypeStock = bloodTypeStock;
        }
        
        public double getHospitalDensity() { return hospitalDensity; }
        public Map<String, Integer> getBloodTypeStock() { return bloodTypeStock; }
    }
    
    class HistoricalData {
        private final double donorResponseRate;
        private final double dataCompleteness;
        
        public HistoricalData(double donorResponseRate, double dataCompleteness) {
            this.donorResponseRate = donorResponseRate;
            this.dataCompleteness = dataCompleteness;
        }
        
        public double getDonorResponseRate() { return donorResponseRate; }
        public double getDataCompleteness() { return dataCompleteness; }
    }
    
    // Simple data classes for BloodDemandForecaster
    class DisasterContext {
        private final String disasterType;
        private final double riskScore;
        
        public DisasterContext(String disasterType, double riskScore) {
            this.disasterType = disasterType;
            this.riskScore = riskScore;
        }
        
        public String getDisasterType() { return disasterType; }
        public double getRiskScore() { return riskScore; }
    }
    
    class PopulationData {
        private final double populationDensity;
        
        public PopulationData(double populationDensity) {
            this.populationDensity = populationDensity;
        }
        
        public double getPopulationDensity() { return populationDensity; }
    }
}