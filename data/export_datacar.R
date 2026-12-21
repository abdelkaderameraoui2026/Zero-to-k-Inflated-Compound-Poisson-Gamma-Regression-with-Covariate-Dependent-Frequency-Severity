# Re-creates data/DataCar.csv from the R package insuranceData (de Jong and Heller, 2008).
# install.packages("insuranceData")
library(insuranceData)
data(dataCar)
write.csv2(dataCar, "DataCar.csv")   # ';' separator, ',' decimal mark, row names in the first column
