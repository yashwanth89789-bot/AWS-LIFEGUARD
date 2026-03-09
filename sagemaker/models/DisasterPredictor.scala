/**
 * LifeGuard AI - Disaster Predictor (Scala Implementation)
 * Big data processing and ML pipeline for disaster prediction
 * Optimized for Apache Spark and large-scale data processing
 */

package ai.lifeguard.sagemaker.models

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.classification.{RandomForestClassifier, GBTClassifier}
import org.apache.spark.ml.feature.{VectorAssembler, StandardScaler, StringIndexer}
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.ml.tuning.{CrossValidator, ParamGridBuilder}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._

import java.time.{LocalDateTime, Month}
import scala.concurrent.Future
import scala.concurrent.ExecutionContext.Implicits.global
import scala.util.{Try, Success, Failure}

class DisasterPredictor(sparkSession: SparkSession) {
  
  import sparkSession.implicits._
  
  // Indian disaster types and their characteristics
  val disasterTypes = Seq("cyclone", "flood", "drought", "earthquake", 
                         "landslide", "heatwave", "coldwave", "thunderstorm")
  
  val riskThresholds = Map(
    "minimal" -> 0.1,
    "low" -> 0.3,
    "moderate" -> 0.5,
    "high" -> 0.7,
    "critical" -> 0.9
  )
  
  // Regional vulnerability factors for India
  val regionalFactors = Map(
    "coastal" -> Map("cyclone" -> 1.5, "flood" -> 1.2, "earthquake" -> 0.8),
    "himalayan" -> Map("earthquake" -> 1.8, "landslide" -> 1.6, "coldwave" -> 1.4),
    "gangetic_plain" -> Map("flood" -> 1.7, "drought" -> 0.9, "heatwave" -> 1.2),
    "western_ghats" -> Map("landslide" -> 1.5, "flood" -> 1.3, "drought" -> 0.7),
    "deccan_plateau" -> Map("drought" -> 1.4, "heatwave" -> 1.3, "earthquake" -> 1.1)
  )
  
  /**
   * Prepare weather features with Indian climate considerations
   */
  def prepareWeatherFeatures(weatherData: Map[String, Any]): Array[Double] = {
    val temperature = weatherData.getOrElse("temperature", 25.0).asInstanceOf[Double]
    val humidity = weatherData.getOrElse("humidity", 50.0).asInstanceOf[Double]
    val pressure = weatherData.getOrElse("pressure", 1013.0).asInstanceOf[Double]
    val windSpeed = weatherData.getOrElse("wind_speed", 0.0).asInstanceOf[Double]
    val rainfall24h = weatherData.getOrElse("rainfall_24h", 0.0).asInstanceOf[Double]
    val rainfall7d = weatherData.getOrElse("rainfall_7d", 0.0).asInstanceOf[Double]
    
    val baseFeatures = Array(temperature, humidity, pressure, windSpeed, rainfall24h, rainfall7d)
    
    // Indian climate-specific derived features
    val heatIndex = calculateHeatIndex(temperature, humidity)
    val monsoonIntensity = rainfall24h / 24.0
    val pressureTrend = weatherData.getOrElse("pressure_trend", 0.0).asInstanceOf[Double]
    
    // Seasonal factors
    val month = LocalDateTime.now().getMonthValue
    val isMonsoon = if (Seq(6, 7, 8, 9).contains(month)) 1.0 else 0.0
    val isWinter = if (Seq(12, 1, 2).contains(month)) 1.0 else 0.0
    val isSummer = if (Seq(3, 4, 5).contains(month)) 1.0 else 0.0
    
    // Cyclone indicators for Indian Ocean
    val cycloneRisk = calculateCycloneRisk(windSpeed, pressure, temperature)
    
    // Monsoon failure indicators
    val monsoonFailureRisk = calculateMonsoonFailureRisk(rainfall7d, month, temperature)
    
    baseFeatures ++ Array(heatIndex, monsoonIntensity, pressureTrend, 
                         isMonsoon, isWinter, isSummer, cycloneRisk, monsoonFailureRisk)
  }
  
  /**
   * Process satellite data for disaster prediction
   */
  def processSatelliteData(satelliteData: Map[String, Any]): Array[Double] = {
    val cloudCover = satelliteData.getOrElse("cloud_cover_percentage", 0.0).asInstanceOf[Double]
    val cloudTopTemp = satelliteData.getOrElse("cloud_top_temperature", 0.0).asInstanceOf[Double]
    val ndvi = satelliteData.getOrElse("ndvi", 0.0).asInstanceOf[Double]
    val landSurfaceTemp = satelliteData.getOrElse("land_surface_temperature", 0.0).asInstanceOf[Double]
    val soilMoisture = satelliteData.getOrElse("soil_moisture", 0.0).asInstanceOf[Double]
    val seaSurfaceTemp = satelliteData.getOrElse("sea_surface_temperature", 0.0).asInstanceOf[Double]
    
    // Derived satellite features for Indian conditions
    val vegetationStress = if (ndvi < 0.3) 1.0 else 0.0  // Drought indicator
    val cloudDevelopment = if (cloudTopTemp < -40) 1.0 else 0.0  // Severe weather
    val thermalAnomaly = Math.abs(landSurfaceTemp - 25.0) / 25.0  // Temperature anomaly
    
    Array(cloudCover, cloudTopTemp, ndvi, landSurfaceTemp, soilMoisture, 
          seaSurfaceTemp, vegetationStress, cloudDevelopment, thermalAnomaly)
  }
  
  /**
   * Analyze historical disaster patterns using Spark
   */
  def analyzeHistoricalPatterns(historicalDF: DataFrame, 
                               location: Map[String, Double]): Future[Map[String, Double]] = {
    Future {
      val lat = location("latitude")
      val lon = location("longitude")
      
      // Filter data by geographic proximity (within 100km)
      val nearbyData = historicalDF.filter(
        sqrt(pow(col("latitude") - lat, 2) + pow(col("longitude") - lon, 2)) < 1.0
      )
      
      // Calculate disaster frequencies by type
      val disasterFrequencies = disasterTypes.map { disasterType =>
        val count = nearbyData.filter(col("disaster_type") === disasterType).count()
        val totalYears = nearbyData.select("year").distinct().count()
        val frequency = if (totalYears > 0) count.toDouble / totalYears else 0.0
        disasterType -> frequency
      }.toMap
      
      // Seasonal risk analysis
      val seasonalRisk = calculateSeasonalRisk(nearbyData, LocalDateTime.now().getMonthValue)
      
      disasterFrequencies + ("seasonal_risk" -> seasonalRisk)
    }
  }
  
  /**
   * Predict disaster risk using ensemble methods
   */
  def predictDisasterRisk(weatherData: Map[String, Any],
                         satelliteData: Map[String, Any],
                         location: Map[String, Double]): Future[DisasterPrediction] = {
    
    Future {
      Try {
        // Prepare feature vectors
        val weatherFeatures = prepareWeatherFeatures(weatherData)
        val satelliteFeatures = processSatelliteData(satelliteData)
        
        // Combine features
        val allFeatures = weatherFeatures ++ satelliteFeatures
        
        // Create DataFrame for prediction
        val predictionDF = Seq(
          (allFeatures.toSeq)
        ).toDF("features_array")
          .withColumn("features", array(col("features_array").getItem(0), 
                                      col("features_array").getItem(1)))
        
        // Apply trained models (placeholder - would load actual models)
        val riskScore = calculateEnsembleRisk(allFeatures, location)
        val disasterType = classifyDisasterType(weatherData, satelliteData, location)
        val riskLevel = classifyRiskLevel(riskScore)
        val confidence = calculatePredictionConfidence(allFeatures)
        
        // Regional adjustments
        val adjustedRisk = applyRegionalAdjustments(riskScore, disasterType, location)
        
        DisasterPrediction(
          riskLevel = riskLevel,
          riskScore = adjustedRisk,
          disasterType = disasterType,
          location = location,
          timestamp = LocalDateTime.now(),
          confidence = confidence,
          weatherFactors = analyzeWeatherFactors(weatherData),
          satelliteFactors = analyzeSatelliteFactors(satelliteData)
        )
        
      } match {
        case Success(prediction) => prediction
        case Failure(exception) => getDefaultPrediction(location, exception)
      }
    }
  }
  
  /**
   * Train disaster prediction models using Spark ML
   */
  def trainModels(trainingData: DataFrame): Future[ModelTrainingResult] = {
    Future {
      // Feature engineering pipeline
      val featureColumns = trainingData.columns.filter(_.startsWith("feature_"))
      val assembler = new VectorAssembler()
        .setInputCols(featureColumns)
        .setOutputCol("rawFeatures")
      
      val scaler = new StandardScaler()
        .setInputCol("rawFeatures")
        .setOutputCol("features")
        .setWithStd(true)
        .setWithMean(true)
      
      val labelIndexer = new StringIndexer()
        .setInputCol("disaster_type")
        .setOutputCol("label")
      
      // Random Forest classifier
      val rf = new RandomForestClassifier()
        .setLabelCol("label")
        .setFeaturesCol("features")
        .setNumTrees(100)
        .setMaxDepth(10)
        .setSeed(42)
      
      // Gradient Boosted Trees
      val gbt = new GBTClassifier()
        .setLabelCol("label")
        .setFeaturesCol("features")
        .setMaxIter(100)
        .setMaxDepth(8)
        .setSeed(42)
      
      // Create pipeline
      val pipeline = new Pipeline()
        .setStages(Array(assembler, scaler, labelIndexer, rf))
      
      // Cross-validation
      val paramGrid = new ParamGridBuilder()
        .addGrid(rf.numTrees, Array(50, 100, 200))
        .addGrid(rf.maxDepth, Array(5, 10, 15))
        .build()
      
      val evaluator = new MulticlassClassificationEvaluator()
        .setLabelCol("label")
        .setPredictionCol("prediction")
        .setMetricName("accuracy")
      
      val cv = new CrossValidator()
        .setEstimator(pipeline)
        .setEvaluator(evaluator)
        .setEstimatorParamMaps(paramGrid)
        .setNumFolds(5)
        .setSeed(42)
      
      // Split data
      val Array(trainingDF, testDF) = trainingData.randomSplit(Array(0.8, 0.2), seed = 42)
      
      // Train model
      val cvModel = cv.fit(trainingDF)
      val bestModel = cvModel.bestModel
      
      // Evaluate on test set
      val predictions = bestModel.transform(testDF)
      val accuracy = evaluator.evaluate(predictions)
      
      // Feature importance (for Random Forest)
      val rfModel = bestModel.asInstanceOf[org.apache.spark.ml.PipelineModel]
        .stages.last.asInstanceOf[RandomForestClassifier]
      
      ModelTrainingResult(
        model = bestModel,
        accuracy = accuracy,
        featureImportance = rfModel.featureImportances.toArray,
        crossValidationMetrics = cvModel.avgMetrics,
        trainingSize = trainingDF.count(),
        testSize = testDF.count()
      )
    }
  }
  
  /**
   * Real-time streaming prediction for continuous monitoring
   */
  def setupStreamingPrediction(inputStream: DataFrame): DataFrame = {
    inputStream
      .withColumn("weather_features", 
        udf((weatherJson: String) => {
          val weatherMap = parseJsonToMap(weatherJson)
          prepareWeatherFeatures(weatherMap)
        }).apply(col("weather_data")))
      .withColumn("satellite_features",
        udf((satelliteJson: String) => {
          val satelliteMap = parseJsonToMap(satelliteJson)
          processSatelliteData(satelliteMap)
        }).apply(col("satellite_data")))
      .withColumn("risk_prediction",
        udf((weatherFeats: Seq[Double], satelliteFeats: Seq[Double], 
             lat: Double, lon: Double) => {
          val location = Map("latitude" -> lat, "longitude" -> lon)
          val allFeatures = (weatherFeats ++ satelliteFeats).toArray
          calculateEnsembleRisk(allFeatures, location)
        }).apply(col("weather_features"), col("satellite_features"), 
                col("latitude"), col("longitude")))
      .withColumn("disaster_type",
        udf((weatherJson: String, satelliteJson: String, 
             lat: Double, lon: Double) => {
          val weatherMap = parseJsonToMap(weatherJson)
          val satelliteMap = parseJsonToMap(satelliteJson)
          val location = Map("latitude" -> lat, "longitude" -> lon)
          classifyDisasterType(weatherMap, satelliteMap, location)
        }).apply(col("weather_data"), col("satellite_data"), 
                col("latitude"), col("longitude")))
      .withColumn("risk_level",
        udf((riskScore: Double) => classifyRiskLevel(riskScore))
          .apply(col("risk_prediction")))
      .withColumn("prediction_timestamp", current_timestamp())
  }
  
  // Helper methods
  private def calculateHeatIndex(temp: Double, humidity: Double): Double = {
    if (temp < 27) temp
    else {
      val tempF = temp * 1.8 + 32
      val hi = -42.379 + 2.04901523 * tempF + 10.14333127 * humidity
      (hi - 32) / 1.8
    }
  }
  
  private def calculateCycloneRisk(windSpeed: Double, pressure: Double, 
                                 temperature: Double): Double = {
    val windFactor = Math.min(windSpeed / 100.0, 1.0)
    val pressureFactor = Math.max(0, (1013 - pressure) / 50.0)
    val tempFactor = Math.max(0, (temperature - 26) / 10.0)
    
    (windFactor + pressureFactor + tempFactor) / 3.0
  }
  
  private def calculateMonsoonFailureRisk(rainfall7d: Double, month: Int, 
                                        temperature: Double): Double = {
    if (Seq(6, 7, 8, 9).contains(month)) {
      val expectedRainfall = 200.0  // Expected weekly rainfall during monsoon
      val rainfallDeficit = Math.max(0, (expectedRainfall - rainfall7d) / expectedRainfall)
      val tempExcess = Math.max(0, (temperature - 30) / 10.0)
      
      (rainfallDeficit + tempExcess) / 2.0
    } else 0.0
  }
  
  private def calculateSeasonalRisk(data: DataFrame, month: Int): Double = {
    val monthlyData = data.filter(col("month") === month)
    val totalDisasters = monthlyData.count()
    val totalMonths = data.select("year", "month").distinct().count()
    
    if (totalMonths > 0) totalDisasters.toDouble / totalMonths else 0.0
  }
  
  private def calculateEnsembleRisk(features: Array[Double], 
                                  location: Map[String, Double]): Double = {
    // Placeholder ensemble calculation
    val weatherRisk = features.take(6).sum / 6.0 / 100.0
    val satelliteRisk = features.drop(6).take(6).sum / 6.0 / 100.0
    val seasonalRisk = getSeasonalRiskFactor(LocalDateTime.now().getMonthValue)
    
    Math.min((weatherRisk + satelliteRisk + seasonalRisk) / 3.0, 1.0)
  }
  
  private def classifyDisasterType(weatherData: Map[String, Any],
                                 satelliteData: Map[String, Any],
                                 location: Map[String, Double]): String = {
    val temp = weatherData.getOrElse("temperature", 25.0).asInstanceOf[Double]
    val rainfall = weatherData.getOrElse("rainfall_24h", 0.0).asInstanceOf[Double]
    val windSpeed = weatherData.getOrElse("wind_speed", 0.0).asInstanceOf[Double]
    val pressure = weatherData.getOrElse("pressure", 1013.0).asInstanceOf[Double]
    
    if (windSpeed > 60 && pressure < 990) "cyclone"
    else if (rainfall > 100) "flood"
    else if (temp > 40) "heatwave"
    else if (rainfall < 1 && temp > 35) "drought"
    else "thunderstorm"
  }
  
  private def classifyRiskLevel(riskScore: Double): String = {
    riskThresholds.find(_._2 <= riskScore).map(_._1).getOrElse("minimal")
  }
  
  private def calculatePredictionConfidence(features: Array[Double]): Double = {
    // Simple confidence based on feature completeness and variance
    val completeness = features.count(_ != 0.0).toDouble / features.length
    val variance = if (features.length > 1) {
      val mean = features.sum / features.length
      features.map(x => Math.pow(x - mean, 2)).sum / features.length
    } else 0.0
    
    Math.min(completeness * (1.0 - Math.min(variance / 100.0, 0.5)), 0.95)
  }
  
  private def applyRegionalAdjustments(riskScore: Double, disasterType: String,
                                     location: Map[String, Double]): Double = {
    val region = determineRegion(location)
    val adjustment = regionalFactors.get(region)
      .flatMap(_.get(disasterType))
      .getOrElse(1.0)
    
    Math.min(riskScore * adjustment, 1.0)
  }
  
  private def determineRegion(location: Map[String, Double]): String = {
    val lat = location("latitude")
    val lon = location("longitude")
    
    // Simplified regional classification for India
    if (lat < 15 && (lon < 77 || lon > 80)) "coastal"
    else if (lat > 28) "himalayan"
    else if (lat > 22 && lat < 28 && lon > 75 && lon < 88) "gangetic_plain"
    else if (lon < 77 && lat > 10 && lat < 20) "western_ghats"
    else "deccan_plateau"
  }
  
  private def getSeasonalRiskFactor(month: Int): Double = {
    val seasonalFactors = Map(
      1 -> 0.3, 2 -> 0.3, 3 -> 0.5, 4 -> 0.7, 5 -> 0.8, 6 -> 0.9,
      7 -> 1.0, 8 -> 1.0, 9 -> 0.9, 10 -> 0.7, 11 -> 0.5, 12 -> 0.3
    )
    seasonalFactors.getOrElse(month, 0.5)
  }
  
  private def analyzeWeatherFactors(weatherData: Map[String, Any]): Map[String, Double] = {
    Map(
      "temperature_risk" -> Math.max(0, weatherData.getOrElse("temperature", 25.0).asInstanceOf[Double] - 35) / 10.0,
      "rainfall_risk" -> Math.min(weatherData.getOrElse("rainfall_24h", 0.0).asInstanceOf[Double] / 100.0, 1.0),
      "wind_risk" -> Math.min(weatherData.getOrElse("wind_speed", 0.0).asInstanceOf[Double] / 100.0, 1.0),
      "pressure_risk" -> Math.max(0, (1013 - weatherData.getOrElse("pressure", 1013.0).asInstanceOf[Double]) / 50.0)
    )
  }
  
  private def analyzeSatelliteFactors(satelliteData: Map[String, Any]): Map[String, Double] = {
    Map(
      "cloud_risk" -> satelliteData.getOrElse("cloud_cover_percentage", 0.0).asInstanceOf[Double] / 100.0,
      "vegetation_stress" -> Math.max(0, (0.5 - satelliteData.getOrElse("ndvi", 0.5).asInstanceOf[Double]) / 0.5),
      "thermal_anomaly" -> Math.abs(satelliteData.getOrElse("land_surface_temperature", 25.0).asInstanceOf[Double] - 25.0) / 25.0
    )
  }
  
  private def parseJsonToMap(jsonString: String): Map[String, Any] = {
    // Placeholder JSON parsing - would use actual JSON library
    Map.empty[String, Any]
  }
  
  private def getDefaultPrediction(location: Map[String, Double], 
                                 exception: Throwable): DisasterPrediction = {
    DisasterPrediction(
      riskLevel = "minimal",
      riskScore = 0.1,
      disasterType = "none",
      location = location,
      timestamp = LocalDateTime.now(),
      confidence = 0.1,
      weatherFactors = Map.empty,
      satelliteFactors = Map.empty,
      error = Some(s"Prediction failed: ${exception.getMessage}")
    )
  }
}

// Case classes for data structures
case class DisasterPrediction(
  riskLevel: String,
  riskScore: Double,
  disasterType: String,
  location: Map[String, Double],
  timestamp: LocalDateTime,
  confidence: Double,
  weatherFactors: Map[String, Double],
  satelliteFactors: Map[String, Double],
  error: Option[String] = None
)

case class ModelTrainingResult(
  model: org.apache.spark.ml.PipelineModel,
  accuracy: Double,
  featureImportance: Array[Double],
  crossValidationMetrics: Array[Double],
  trainingSize: Long,
  testSize: Long
)

// Companion object for utility functions
object DisasterPredictor {
  
  def createSparkSession(appName: String = "LifeGuardAI-DisasterPredictor"): SparkSession = {
    SparkSession.builder()
      .appName(appName)
      .config("spark.sql.adaptive.enabled", "true")
      .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
      .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
      .getOrCreate()
  }
  
  def main(args: Array[String]): Unit = {
    val spark = createSparkSession()
    val predictor = new DisasterPredictor(spark)
    
    // Example usage
    val weatherData = Map(
      "temperature" -> 38.0,
      "humidity" -> 75.0,
      "pressure" -> 995.0,
      "wind_speed" -> 45.0,
      "rainfall_24h" -> 25.0,
      "rainfall_7d" -> 150.0
    )
    
    val satelliteData = Map(
      "cloud_cover_percentage" -> 80.0,
      "ndvi" -> 0.3,
      "land_surface_temperature" -> 35.0,
      "sea_surface_temperature" -> 29.0
    )
    
    val location = Map(
      "latitude" -> 19.0760,
      "longitude" -> 72.8777
    )
    
    // Make prediction
    val predictionFuture = predictor.predictDisasterRisk(weatherData, satelliteData, location)
    
    predictionFuture.foreach { prediction =>
      println(s"Disaster Prediction: ${prediction}")
    }
    
    spark.stop()
  }
}