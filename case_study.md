# Review-to-Product Case Study

- Experiment: experiments/runs/20261206_042540_LATE_INTERACTION_LTR_contriever_lateinteraction_listwise_in_batch_8ad68c
- Architecture: late_interaction
- Ranking objective: listwise
- Validation Recall@10: 0.5135

## Successful example
- query_id: TR00009
- target item_id: I25907
- target rank: 1

### Five reviews
1. ARRIVED BROKEN AREIVED BROKEN!!! Handle was broken and cracked very dangerous
2. My sister adores it. [[VIDEOID:6f23bf34ad2ec3e3b0acad8579f15a6b]] I bought this because my mother introduced my sister and I to I Love Lucy when we were both very little and my sister fell in love with the show, with the "Lucy does a commercial" episode as her all time favorite. She can recite the entire commercial flawlessly and reenact it with such precision, you'd think she was a modern day Lucy. so I thought this mug would be the perfect gift for her birthday and perfect it was.<br /><br />When I let her unwrap this and she saw what it was, she instantly looked ecstatic. She sat on the bed and recited the commercial while holding the mug and now it's the only cup she drinks from.<br /><br />I have read other people had bad experiences with the cup coming broken but mine came in perfect condition as you can see from the video posted. I'm happy with it and i'm even more happy that my sister is happy. I couldn't be happier. It put a smile on her face that I won't ever forget.<br />Bottom line, if you want to make the ultimate I Love Lucy fan happy, get them this cup! You will not regret it.
3. Cute, but broken. I love the cup. It's super cute. I'm not giving 5 stars because the spoon came broken.
4. Great Gift! Bought this as a gift for my grandma who loves I Love Lucy. Packaging is super cute, looks like a collectors item. My product did not come damaged like other reviews and was very nice and sturdy!
5. Great Gift I bought this for my mom for Christmas. I Love Lucy is one of her favorite tv shows. The design is high quality, and the cup is well-made. The cup came very well packaged, so I had no issues with chips, and the little red spoon came in perfect condition. Would recommend to anyone who is an I Love Lucy fan.

### Target product
- item_id: I25907
  - title: I Love Lucy Mug - 11 oz - Vitameatavegamin With spoon
  - description: Ceramic Coffee Mug - I love Lucy 11 Oz

### Top-5 retrieved products
#### Rank 1 — item_id I25907 (score: 16.731334686279297)
- item_id: I25907
  - title: I Love Lucy Mug - 11 oz - Vitameatavegamin With spoon
  - description: Ceramic Coffee Mug - I love Lucy 11 Oz
#### Rank 2 — item_id I00101 (score: 10.053043365478516)
- item_id: I00101
  - title: AQUARIUS I Love Lucy Tin Lunch Box
  - description: From the Manufacturer You won't need to shout I love lucy if you have this adorable tin lunchbox featuring many of the most popular pics of the queen of comedy herself. It measures 7.75" x 6.75" x 4.13". Totally darling.
#### Rank 3 — item_id I26535 (score: 9.430353164672852)
- item_id: I26535
  - title: Jumway Not A Day Over Fabulous Mug - Birthday Gifts for Women - Funny Birthday Gift Ideas for Her, Friends, Coworkers, Her, Wife, Mom, Daughter, Sister, Aunt Ceramic Marble Mug 14 Oz Grey
#### Rank 4 — item_id I34644 (score: 9.371875762939453)
- item_id: I34644
  - title: Anne of Green Gables by Lucy Maud Montgomery Mug. Coffee Mug with Anne of Green Gables book design, Literature Mug, Book Mug, Bookish Mug, Book Lover Mug
  - description: Anne of Green Gables by Lucy Maud Montgomery Mug. Coffee Mug with Anne of Green Gables book Title and Book Pages, Bookish Gift, Literature Mug, Book Lover Mug. A classic a 1908 novel "Anne of Green Gables" written by Lucy Maud Montgomery. This Anne of Green Gables book themed coffee mug would make a great gift for any book and coffee lover! Product Details: -11oz ceramic mug -Dishwasher & Microwave safe
#### Rank 5 — item_id I02260 (score: 9.225592613220215)
- item_id: I02260
  - title: I Love You More, Your Favorite Child Funny Coffee Mug - Best Mom & Dad Gifts - Gag Gifts for Mom, Dad from Daughter, Son, Kids - Novelty Birthday Present Idea for Parents - Fun Cup for Men, Women

## Failure example
- query_id: TR02594
- target item_id: I13716
- target rank: Not in Top-10

### Five reviews
1. Great knife for artesian bread Cut through sourdough bread without any issue! I’ve tried other cheaper bread knives! It is worth the price!!!! Love the knife. Just wish the handle was a bit longer
2. Expensive but worth it! High quality and works well. It is expensive but it's worth it if you really need one.
3. Great Knife I bought this as an extra knife to match our set. It’s a great big knife that I use all the time. Sturdy and sharp all the time.
4. Good, sharp knife! We had looked at different knives for my sourdough bread. I’m glad we ordered this one since it’s really sharp and cuts through the bread so well, better than any that I’ve used.
5. Best bread knife I’ve ever used! The blade design for cutting bread.

### Target product
- item_id: I13716
  - title: WÜSTHOF Classic 9" Bread Knife, Silver
  - description: This Wüsthof Classic bread knife, 23 cm is enhanced with a very remarkable serrated pattern. Compared to single-serrated blades, this knife is enhanced with a double-serrated blade. This means that it retains its sharpness longer, doesn't need as much pressure and leaves you with very accurate, smooth cuts. Loaves of bread with a hard crust are not crushed when sliced, and even bread with soft crusts are nicely cut, without tearing the delicate surface. Wüsthof Classic blade: razor-sharp stainless steel The blade made from chromium-vanadium steel (X50CrMoV15) is forged from one solid piece of steel. It is sharpened according to Wüsthof’s PEtec technology. This means that for each blade a sharpening angle is determined with the help of a computer. Afterwards it is precisely sharpened on a wet sharpening stone. After thorough inspection each knife leaves the production line, ready for a life of intensive use. Wüsthof processes the steel in a specific way to make sure it has a high hardness of 58 Rockwell. As such the knife retains its sharpness for a really long time. However, if you notice that the knife is not as sharp as it used to be, all you have to do is move it over a honing steel. The result is a razor-sharp knife that is amazing to use. Wüsthof Classic handle: sustainable and hygienic This knife is a combination of a forged blade and an ergonomic handle made from black POM, a very sustainable type of plastic. The handle can withstand all substances you find in the kitchen. The handle was traditionally and seamlessly riveted to the blade with three rivets. As such dirt can never accumulate in between the blade and the handle. The crop protects your fingers from unnecessary contact with the edge. What more could you possibly ask for? Wüsthof Classic: the classic Wüsthof collection The Classic is the most extensive Wüsthof collection on the market today. It is comprised of over 80 different kitchen knives, amongst which different sizes of chef’s knives, bread knives and carving knives. Because this collection has the most versions of all possible knives, you can easily comprise your own perfect knife set. A knife set with a knife block of chef’s case is, of course, also an option. Both amateur and professional chef’s love working with these kitchen knives. They are enhanced with the NSF hygiene mark.

### Top-5 retrieved products
#### Rank 1 — item_id I31902 (score: 16.074546813964844)
- item_id: I31902
  - title: Bread Knife, Oylln German High Carbon Stainless Steel Professional Grade Serrated Bread Knife, 8 Inches Sharp Bread Slicing Knife with Ergonomic Pakkawood Handle for Slicing Crusty Bread, Bagels, Cake
#### Rank 2 — item_id I11311 (score: 15.859742164611816)
- item_id: I11311
  - title: Sunnecko Serrated Bread Knife 8 Inch, Razor Sharp Slicing Knife Forged of German High Carbon Stainless Steel with Wood Handle Gift Box-Professional Serrated Knife for Homemade Bread
#### Rank 3 — item_id I26398 (score: 15.767475128173828)
- item_id: I26398
  - title: Black Serrated Bread Knife 8 Inch, Bread Knife Serrated with Sheath, Stainless Steel Bread Knife for Homemade Bread
#### Rank 4 — item_id I10682 (score: 15.636052131652832)
- item_id: I10682
  - title: Walfos Bread Knife with Sheath, Serrated Bread Knife with Upgraded Stainless Steel, Ultra-Sharp, 8-Inch Blade, Bread Slice Knife for Slicing Homemade Bread, Bagels, Cake
#### Rank 5 — item_id I08536 (score: 15.370742797851562)
- item_id: I08536
  - title: PAUDIN Bread Knife, 8 Inch High Carbon Stainless Steel Serrated Bread Knife, Ultra Sharp Wide Edge Cake Knives with Ergonomic Hollow Handle for Slicing Bread, Cake and Bagels

## Discussion notes (complete after inspecting the examples)
- Identify review phrases that directly match product title, name, or description.
- Note attributes shared by competing products and details that distinguish the target.
- For the failure, check whether the target was absent from the BM25 Top-200 pool or was retrieved but ranked below 10.
- Consider review ambiguity, sparse catalog descriptions, vocabulary mismatch, and the limitations of the candidate-generation/reranking stages.

These examples are selected from the fixed validation split, not the unlabeled test set.