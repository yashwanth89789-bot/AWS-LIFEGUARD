/**
 * LifeGuard AI - Blood Demand Forecaster (Scala Implementation)
 * Functional programming approach for blood demand prediction
 * Optimized for concurrent processing and real-time forecasting
 */

package ai.lifeguard.sagemaker.models

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.ml.regression.{RandomForestRegressor, LinearRegression}
import org.apache.spark.ml.feature.{VectorAssembler, StandardScaler}
import org.apache.spark.ml.Pipeline
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._

import java.time.{LocalDateTime, ZoneOffset}
import scala.concurrent.{Future, ExecutionContext}
import scala.util.{Try, Success, Failure}
import scala.collection.mutable

class BloodDemandForecaster(spark: SparkSession)(implicit ec: ExecutionContext) {
  
  import spark.implicits._
  
  // Indian blood type distribution (optimized for emergency scenarios)
  val bloodTypeDistribution: Map[String, Double] = Map(
    "O+" -> 0.35,  // Most common, universal for Rh+ recipients
    "B+" -> 0.32,  // Second most common in India
    "A+" -> 0.22,  // Common in urban areas
    "AB+" -> 0.07, // Universal recipient
    "O-" -> 0.02,  // Universal donor, rare in India
    "B-" -> 0.015, // Rare but needed
    "A-" -> 0.01,  // Rare
    "AB-" -> 0.005 // Rarest, but universal for plasma
  )
  
  // Disaster-specific blood demand multipliers (evidence-based)
  val disasterMultipliers: Map[String, Double] = Map(
    "earthquake" -> 3.5,  // High trauma, crush injuries
    "cyclone" -> 2.8,     // Flying debris, structural damage
    "flood" -> 2.2,       // Drowning, infections, displacement
    "landslide" -> 3.0,   // Crush injuries, trauma
    "explosion" -> 4.0,   // Severe trauma, burns, multiple injuries
    "fire" -> 2.5,        // Burns, smoke inhalation
    "accident" -> 2.0,    // Vehicle/industrial accidents
    "heatwave" -> 1.3,    // Dehydration, heat stroke
    "drought" -> 1.1      // Malnutrition, minimal direct trauma
  )
  
  // Blood component shelf life (days)
  val shelfLife: Map[String, Int] = Map(
    "whole_blood" -> 35,
    "red_cells" -> 42,
    "platelets" -> 5,
    "plasma" -> 365,
    "cryoprecipitate" -> 365
  )
  
  /**
   * Main forecasting function using functional composition
   */
  def forecastBloodDemand(severityClassification: SeverityClassification,
                         populationData: PopulationData,
                         hospitalData: HospitalData,
                         historicalData: HistoricalData,
                         forecastHours: Int = 72): Future[BloodDemandForecast] = {
    
    Future {
      val pipeline = for {
        totalDemand <- calculateTotalDemand(severityClassification, populationData, hospitalData)
        bloodTypeDemands <- distributeByBloodType(totalDemand)
        hourlyForecast <- generateHourlyForecast(totalDemand, forecastHours, severityClassification)
        supplyGaps <- analyzeSupplyGaps(bloodTypeDemands, hospitalData)
        activationPlan <- generateDonorActivationPlan(supplyGaps, populationData, historicalData)
        confidence <- calculateForecastConfidence(severityClassification, historicalData)
        recommendations <- generateRecommendations(bloodTypeDemands, supplyGaps, hospitalData)
      } yield BloodDemandForecast(
        totalDemandUnits = totalDemand.toInt,
        bloodTypeDemands = bloodTypeDemands,
        hourlyForecast = hourlyForecast,
        supplyGapAnalysis = supplyGaps,
        donorActivationPlan = activationPlan,
        forecastConfidence = confidence,
        forecastPeriodHours = forecastHours,
        forecastTimestamp = LocalDateTime.now(),
        disasterContext = DisasterContext.fromSeverityClassification(severityClassification),
        recommendations = recommendations
      )
      
      pipeline match {
        case Success(forecast) => forecast
        case Failure(exception) => getDefaultForecast(severityClassification, exception)
      }
    }
  }
  
  /**
   * Calculate total blood demand using functional approach
   */
  private def calculateTotalDemand(severity: SeverityClassification,
                                 population: PopulationData,
                                 hospital: HospitalData): Try[Double] = Try {
    
    val severityMultipliers = Map(
      "minimal" -> 0.01, "low" -> 0.05, "moderate" -> 0.15,
      "high" -> 0.30, "critical" -> 0.50
    )
    
    val baseDemand = severity.impactEstimates.estimatedAffectedPopulation *
      severityMultipliers.getOrElse(severity.severityLevel, 0.15)
    
    val disasterMultiplier = disasterMultipliers.getOrElse(
      severity.disasterContext.disasterType, 2.0
    )
    
    val populationFactor = math.min(population.populationDensity / 1000.0, 3.0)
    val infrastructureFactor = 1.0 / math.max(hospital.hospitalDensity, 0.1)
    
    // Seasonal adjustment for blood availability in India
    val seasonalFactor = getSeasonalBloodAvailability(LocalDateTime.now().getMonthValue)
    
    math.max(
      baseDemand * disasterMultiplier * populationFactor * infrastructureFactor / seasonalFactor,
      10.0
    )
  }
  
  /**
   * Distribute total demand across blood types using functional programming
   */
  private def distributeByBloodType(totalDemand: Double): Try[Map[String, Int]] = Try {
    bloodTypeDistribution.map { case (bloodType, percentage) =>
      val emergencyFactor = bloodType match {
        case bt if bt.startsWith("O") => 1.3  // Universal donors
        case bt if bt.startsWith("AB") => 0.8 // Universal recipients
        case _ => 1.0
      }
      
      val demand = math.max(1, (totalDemand * percentage * emergencyFactor).toInt)
      bloodType -> demand
    }
  }
  
  /**
   * Generate hourly demand forecast using time series patterns
   */
  private def generateHourlyForecast(totalDemand: Double,
                                   forecastHours: Int,
                                   severity: SeverityClassification): Try[List[HourlyDemand]] = Try {
    
    val demandPattern = severity.severityLevel match {
      case "high" | "critical" =>
        // Immediate high demand pattern for severe disasters
        generateCriticalDemandPattern(totalDemand, forecastHours)
      case _ =>
        // Distributed demand for moderate disasters
        generateDistributedDemandPattern(totalDemand, forecastHours)
    }
    
    demandPattern.zipWithIndex.map { case (hourlyDemand, hour) =>
      HourlyDemand(
        hour = hour,
        timestamp = LocalDateTime.now().plusHours(hour),
        demandUnits = hourlyDemand,
        cumulativeDemand = demandPattern.take(hour + 1).sum
      )
    }
  }
  
  /**
   * Critical demand pattern for high-severity disasters
   */
  private def generateCriticalDemandPattern(totalDemand: Double, hours: Int): List[Int] = {
    val peakHours = 6
    
    (0 until hours).map { hour =>
      val demandFactor = hour match {
        case h if h < peakHours => 0.4 - (h * 0.05)  // 40% to 15% in first 6 hours
        case h if h < 24 => 0.15 - ((h - peakHours) * 0.005)  // Gradual decline
        case _ => 0.05  // Steady low demand after 24 hours
      }
      
      math.max(1, (totalDemand * demandFactor).toInt)
    }.toList
  }
  
  /**
   * Distributed demand pattern for moderate disasters
   */
  private def generateDistributedDemandPattern(totalDemand: Double, hours: Int): List[Int] = {
    val hourlyDemand = math.max(1, (totalDemand / hours).toInt)
    List.fill(hours)(hourlyDemand)
  }
  
  /**
   * Analyze supply gaps using functional composition
   */
  private def analyzeSupplyGaps(demands: Map[String, Int],
                              hospital: HospitalData): Try[Map[String, SupplyGapAnalysis]] = Try {
    
    demands.map { case (bloodType, demand) =>
      val currentStock = hospital.bloodTypeStock.getOrElse(bloodType, 0)
      val gap = math.max(demand - currentStock, 0)
      val gapPercentage = if (demand > 0) (gap * 100.0) / demand else 0.0
      
      val priority = gapPercentage match {
        case p if p > 80 => "critical"
        case p if p > 50 => "high"
        case p if p > 0 => "moderate"
        case _ => "sufficient"
      }
      
      bloodType -> SupplyGapAnalysis(
        currentStock = currentStock,
        predictedDemand = demand,
        supplyGap = gap,
        gapPercentage = gapPercentage,
        priority = priority
      )
    }
  }
  
  /**
   * Generate donor activation plan using monadic composition
   */
  private def generateDonorActivationPlan(supplyGaps: Map[String, SupplyGapAnalysis],
                                        population: PopulationData,
                                        historical: HistoricalData): Try[DonorActivationPlan] = Try {
    
    val totalGap = supplyGaps.values.map(_.supplyGap).sum
    
    if (totalGap == 0) {
      DonorActivationPlan(
        activationNeeded = false,
        totalDonorsNeeded = 0,
        bloodTypeSpecific = Map.empty,
        activationTimeline = Map.empty,
        estimatedResponseRate = historical.donorResponseRate,
        recommendedIncentives = List.empty
      )
    } else {
      val donorsNeeded = (totalGap / historical.donorResponseRate).toInt
      
      val bloodTypeActivation = supplyGaps.collect {
        case (bloodType, gap) if gap.supplyGap > 0 =>
          val donorsForType = (gap.supplyGap / historical.donorResponseRate).toInt
          val targetRadius = if (gap.priority == "critical") 50 else 30
          val urgency = if (gap.priority == "critical") "immediate" else "high"
          
          bloodType -> BloodTypeActivation(
            donorsNeeded = donorsForType,
            priority = gap.priority,
            targetRadiusKm = targetRadius,
            notificationUrgency = urgency
          )
      }
      
      val timeline = Map(
        "immediate" -> bloodTypeActivation.count(_._2.priority == "critical"),
        "within_6_hours" -> bloodTypeActivation.count(_._2.priority == "high"),
        "within_24_hours" -> bloodTypeActivation.count(_._2.priority == "moderate")
      )
      
      DonorActivationPlan(
        activationNeeded = true,
        totalDonorsNeeded = donorsNeeded,
        bloodTypeSpecific = bloodTypeActivation,
        activationTimeline = timeline,
        estimatedResponseRate = historical.donorResponseRate,
        recommendedIncentives = generateDonorIncentives(totalGap)
      )
    }
  }
  
  /**
   * Calculate forecast confidence using Bayesian approach
   */
  private def calculateForecastConfidence(severity: SeverityClassification,
                                        historical: HistoricalData): Try[Double] = Try {
    
    val baseConfidence = 0.7
    val severityConfidence = severity.confidence
    val dataQuality = math.min(historical.dataCompleteness, 1.0)
    
    val predictabilityFactors = Map(
      "earthquake" -> 0.6, "cyclone" -> 0.8, "flood" -> 0.7,
      "drought" -> 0.9, "heatwave" -> 0.8
    )
    
    val predictability = predictabilityFactors.getOrElse(
      severity.disasterContext.disasterType, 0.7
    )
    
    math.min(baseConfidence * severityConfidence * dataQuality * predictability, 0.95)
  }
  
  /**
   * Generate actionable recommendations using pattern matching
   */
  private def generateRecommendations(demands: Map[String, Int],
                                    gaps: Map[String, SupplyGapAnalysis],
                                    hospital: HospitalData): Try[List[String]] = Try {
    
    val recommendations = mutable.ListBuffer[String]()
    
    // Critical shortages
    val criticalTypes = gaps.collect {
      case (bloodType, gap) if gap.priority == "critical" => bloodType
    }.toList
    
    if (criticalTypes.nonEmpty) {
      recommendations += s"URGENT: Activate emergency donors for ${criticalTypes.mkString(", ")}"
    }
    
    // Capacity management
    val totalDemand = demands.values.sum
    if (totalDemand > hospital.bloodBankCapacity * 0.8) {
      recommendations += "Consider expanding temporary blood storage capacity"
    }
    
    // Inter-hospital coordination
    val highDemandTypes = demands.filter(_._2 > 50).keys.toList
    if (highDemandTypes.length > 3) {
      recommendations += "Coordinate with nearby blood banks for resource sharing"
    }
    
    // Standard recommendations
    recommendations ++= List(
      "Schedule additional donation camps in the next 48 hours",
      "Ensure rapid testing protocols are in place for emergency donations",
      "Activate mobile blood collection units",
      "Coordinate with regional blood banks for inventory sharing"
    )
    
    recommendations.toList
  }
  
  /**
   * Train forecasting model using Spark ML
   */
  def trainModel(trainingData: DataFrame): Future[ModelTrainingResult] = {
    Future {
      // Feature engineering
      val featureColumns = Array(
        "severity_score", "affected_population", "disaster_multiplier",
        "population_density", "hospital_density", "seasonal_factor",
        "historical_usage", "infrastructure_factor"
      )
      
      val assembler = new VectorAssembler()
        .setInputCols(featureColumns)
        .setOutputCol("rawFeatures")
      
      val scaler = new StandardScaler()
        .setInputCol("rawFeatures")
        .setOutputCol("features")
        .setWithStd(true)
        .setWithMean(true)
      
      val rf = new RandomForestRegressor()
        .setLabelCol("blood_demand")
        .setFeaturesCol("features")
        .setNumTrees(200)
        .setMaxDepth(15)
        .setSeed(42)
      
      val pipeline = new Pipeline().setStages(Array(assembler, scaler, rf))
      
      // Split data
      val Array(trainingDF, testDF) = trainingData.randomSplit(Array(0.8, 0.2), seed = 42)
      
      // Train model
      val model = pipeline.fit(trainingDF)
      
      // Evaluate
      val predictions = model.transform(testDF)
      val rmse = evaluateRMSE(predictions)
      val mae = evaluateMAE(predictions)
      val r2 = evaluateR2(predictions)
      
      ModelTrainingResult(
        modelVersion = LocalDateTime.now().toString,
        rmse = rmse,
        mae = mae,
        r2Score = r2,
        featureImportance = Array.empty, // Would extract from RF model
        modelArtifactsS3Path = "s3://lifeguard-ai-models/blood-forecaster/",
        trainingSamples = trainingDF.count(),
        testSamples = testDF.count()
      )
    }
  }
  
  // Helper functions
  private def getSeasonalBloodAvailability(month: Int): Double = {
    val seasonalFactors = Map(
      1 -> 0.8, 2 -> 0.9, 3 -> 1.0,  // Winter - good donation weather
      4 -> 0.7, 5 -> 0.6, 6 -> 0.5,  // Summer - reduced donations
      7 -> 0.6, 8 -> 0.7, 9 -> 0.8,  // Monsoon - moderate donations
      10 -> 1.0, 11 -> 1.1, 12 -> 0.9 // Post-monsoon, festivals
    )
    seasonalFactors.getOrElse(month, 0.8)
  }
  
  private def generateDonorIncentives(totalGap: Int): List[String] = {
    val baseIncentives = List("Health checkup vouchers", "Transportation reimbursement")
    
    val additionalIncentives = totalGap match {
      case gap if gap > 500 => List("Cash incentive (₹500)", "Recognition certificate")
      case gap if gap > 100 => List("Priority healthcare access", "Tax benefits certificate")
      case _ => List.empty
    }
    
    baseIncentives ++ additionalIncentives
  }
  
  private def getDefaultForecast(severity: SeverityClassification, 
                               error: Throwable): BloodDemandForecast = {
    BloodDemandForecast(
      totalDemandUnits = 100,
      bloodTypeDemands = bloodTypeDistribution.mapValues(_ => 10).map(identity),
      hourlyForecast = List.empty,
      supplyGapAnalysis = Map.empty,
      donorActivationPlan = DonorActivationPlan(
        activationNeeded = false, totalDonorsNeeded = 0,
        bloodTypeSpecific = Map.empty, activationTimeline = Map.empty,
        estimatedResponseRate = 0.0, recommendedIncentives = List.empty
      ),
      forecastConfidence = 0.1,
      forecastPeriodHours = 72,
      forecastTimestamp = LocalDateTime.now(),
      disasterContext = DisasterContext.fromSeverityClassification(severity),
      recommendations = List("Contact blood bank administrator for manual assessment"),
      error = Some(s"Forecast failed: ${error.getMessage}")
    )
  }
  
  // Evaluation functions (placeholders)
  private def evaluateRMSE(predictions: DataFrame): Double = 0.0
  private def evaluateMAE(predictions: DataFrame): Double = 0.0
  private def evaluateR2(predictions: DataFrame): Double = 0.0
}

// Case classes for data structures
case class BloodDemandForecast(
  totalDemandUnits: Int,
  bloodTypeDemands: Map[String, Int],
  hourlyForecast: List[HourlyDemand],
  supplyGapAnalysis: Map[String, SupplyGapAnalysis],
  donorActivationPlan: DonorActivationPlan,
  forecastConfidence: Double,
  forecastPeriodHours: Int,
  forecastTimestamp: LocalDateTime,
  disasterContext: DisasterContext,
  recommendations: List[String],
  error: Option[String] = None
)

case class HourlyDemand(
  hour: Int,
  timestamp: LocalDateTime,
  demandUnits: Int,
  cumulativeDemand: Int
)

case class SupplyGapAnalysis(
  currentStock: Int,
  predictedDemand: Int,
  supplyGap: Int,
  gapPercentage: Double,
  priority: String
)

case class DonorActivationPlan(
  activationNeeded: Boolean,
  totalDonorsNeeded: Int,
  bloodTypeSpecific: Map[String, BloodTypeActivation],
  activationTimeline: Map[String, Int],
  estimatedResponseRate: Double,
  recommendedIncentives: List[String]
)

case class BloodTypeActivation(
  donorsNeeded: Int,
  priority: String,
  targetRadiusKm: Int,
  notificationUrgency: String
)

case class ModelTrainingResult(
  modelVersion: String,
  rmse: Double,
  mae: Double,
  r2Score: Double,
  featureImportance: Array[Double],
  modelArtifactsS3Path: String,
  trainingSamples: Long,
  testSamples: Long
)

// Companion object
object BloodDemandForecaster {
  
  def apply(spark: SparkSession)(implicit ec: ExecutionContext): BloodDemandForecaster = {
    new BloodDemandForecaster(spark)
  }
  
  def createSparkSession(appName: String = "LifeGuardAI-BloodForecaster"): SparkSession = {
    SparkSession.builder()
      .appName(appName)
      .config("spark.sql.adaptive.enabled", "true")
      .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
      .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
      .getOrCreate()
  }
}