using Microsoft.ML;
using Microsoft.ML.Data;

namespace MeachineLearningCode
{
    internal class Program
    {
        static List<InsuranceData> GetData() { 
        return new List<InsuranceData> { 
         new InsuranceData{ Age=10,Premium=2000},
         new InsuranceData{ Age=20,Premium=4000},
         new InsuranceData{ Age=30,Premium=6000},
         new InsuranceData{ Age=40,Premium=8000},
         new InsuranceData{ Age=50,Premium=10000},
         new InsuranceData{ Age=60,Premium=12000},
         new InsuranceData{ Age=70,Premium=14000},
         new InsuranceData{ Age=80,Premium=16000},
         new InsuranceData{ Age=90,Premium=18000},
         new InsuranceData{ Age=100,Premium=20000}
        };
        }
        static void Main(string[] args)
        {
            var mlContext = new MLContext();
            var data = mlContext.Data.LoadFromEnumerable(GetData());//this is data
            var pipeline = mlContext.Transforms
                .Concatenate("f1", "Age")
                .Append(mlContext.Regression.Trainers
                .Ols(labelColumnName: "Premium", featureColumnName: "f1"));
            var model=pipeline.Fit(data);
            var pe = mlContext.Model.CreatePredictionEngine<InsuranceData, PredictionEngine>(model);
            var prediction = pe.Predict(new InsuranceData {Age=54 });
            Console.WriteLine($"Resule:{prediction.PredictedPremium}");
            Console.Read();

        }

    }
    public class InsuranceData
    { 
    public float Age { get; set; }
    public float Premium { get; set; }

    }
    public class PredictionEngine
    {
        [ColumnName("Score")]
        public float PredictedPremium { get; set; }
    }
}
