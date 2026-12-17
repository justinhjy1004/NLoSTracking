beam presentation

# intro 

 - planning to do tracking, problem continuous movement, discretely fingerprinted/survey map, how to make things continuous?

 - tried out two main methods, (1) run classification algo then combine the coordinates (2) interpolate the map (filling in missing piece) mainly to test if we can achieve <= 1m accuracy

 - (1) is based on discrete fingerprints -> get top k based on probability, combine based on different methods to make it continuous
 - (2) interpolate the existing map -> densify the area -> run classification like how Nestor did

 - How do we test? Using existing data, we do masking, but based on the following rules. (a) since we are interpolating (taking the average, median), some points cannot be masked and (b) interpolation are based on nearest neigbors

 - masking is not completely random, if nearest neighbor is masked, then we don't mask you to prevent having to interpolate points more than 1m away, we use all 6 APs, but different combination of features

 - constructing graphs and example of masking (add image here, I can add it if it is hard for you)

# combining classification

- construction of graphs with random masking
- run classification algorithms (list them) and provide probabilities, different combination methods, and also different, different features, and different top ks
- threshold tested (idea low probability points that could lead to worse performance)
- test for points that were not masked (nearly perfect predictions) 
- masked points predictions based on this method is not that good. We are still getting >= 1m of inaccuracies on average
- best combination and conclusions, compare RSS, RTT etc. too. I think RSS is pretty shit if I am not mistaken

# interpolation

- Used the same random masking methods
- used different interpolation based on direct neighbors, include regular interpolation (interpolate the masked values) and also densification (interpolate between values we never measured)
- run classification algorithm
- state results, best combination, and conclusion of this method

# Ideas and Next step

- brainstorm it with me!

