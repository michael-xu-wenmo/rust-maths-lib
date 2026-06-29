#This is what the API should look like. May change if include more features.#

use maths::*;

let a = zeros::<f64,2>([2,3]);
let b = full_like<i32,2>(a,2);

println!("{}", a);

let d = dot(a,b);
let c = sin(d);
