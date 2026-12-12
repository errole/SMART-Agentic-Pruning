# Study 1 certified checkpoints: 25 lost FreebaseQA items per checkpoint (2026-12-11)

**EXPLORATORY, descriptive.** Companion to `docs/hw_followup_report.md` (second addendum). Each item is right for the dense model and wrong for the certified checkpoint. For each checkpoint, the lost ids are sorted and 25 are drawn with `numpy.random.default_rng(0).choice(n, 25, replace=False)`, listed in id order. Source: `~/cap-prune-runs/hw-followup/study1/format_check.json`. Answers are the stored first lines.

## S1: SmolLM3-3B-Base, mask `cf9d01b0b247d6389c79` (runs cap_klprobe__t00__s0, cap_top1__t00__s0, ppl_top1__t00__s0)

86 items lost.

| # | question | gold | dense | checkpoint |
|---|---|---|---|---|
| 1 | What is the only country that Denmark borders? | germany | germany | sweden |
| 2 | Who plays Lynette Scavo in the TV series Desperate Housewives? | felicity huffman | felicity huffman | martha hellman |
| 3 | Who plays Gabrielle Solis in the US TV series Desperate Housewives? | eva longoria | Eva Longoria | Marcia Cross |
| 4 | Who wrote the 'Father Brown' crime stories? | g. k. chesterton | g k chesterton | G.K. Chesterton |
| 5 | Who directed the film `Almost Famous` based on his own experiences as a rock reporter in the 70s for Led Zeppelin? | cameron crowe | Cameron Crowe | catherine hardwicke |
| 6 | Who had a hit in 1983 with 'It's Raining Men'? | the weather girls | the weather girls | the weathermen |
| 7 | What was the first film to feature the characters of Jay and Silent Bob? | clerks | clerks | Jay and silent bob strike back |
| 8 | Which company produces the fragrances 'Opium' and 'Kouros'? | yves saint laurent | yves saint laurent | guerlain |
| 9 | Where would you find the Apennines mountain range? | italy | italy | in Italy (contains gold) |
| 10 | How were 'Mistress Ford' and 'Mistress Page' collectively known in the title of a Shakespeare play? | the merry wives of windsor | the merry wives of windsor | the taming of the shrew (exemplar text) |
| 11 | What is the name of the 'Artist's Quarter' in Paris? | montmartre | Montmartre | le Marais |
| 12 | Which English composer wrote The Planets, Somerset Rhapsody and the ballet The Perfect Fool? | gustav holst | Gustav Holst | sir thomas more |
| 13 | Which English-born businessman and politician was Rhodesia named after? | cecil rhodes | cecil rhodes | charles cecil rhodes (contains gold) |
| 14 | Who wrote the 'Sabre Dance'? | aram khachaturian | aram khachaturian | armenian composer Aram Khachaturian (contains gold) |
| 15 | Which Wisconsin salesman developed a safety razor in 1901? | king camp gillette | king camp gillette | king c. king |
| 16 | From which plant do we get the spice saffron? | crocus | crocus | crocus sativus (contains gold) |
| 17 | La Sombra del Viento (The Shadow of the Wind)? | carlos ruiz zafon | carlos ruiz zafon | the shadow of the wind |
| 18 | In the United Kingdom, what is The Solent? | strait | a strait | a strait between the Isle of Wight and the mainland (contains gold) |
| 19 | In Swan Lake, what is the name of the princess turned into a swan by an evil curse? | odette | odette | swan maiden |
| 20 | Babe Ruth played for which Major League Baseball team between 1914 and 1919? | boston red sox | the boston red sox | the New York Yankees |
| 21 | What US state has the longest coastline? | alaska | alaska | california |
| 22 | In a 2014 Classic FM poll, which Vaughan Williams piece was voted the UK's favourite? | the lark ascending | the lark ascending | the london symphony |
| 23 | In the British sitcom Absolutely Fabulous, what is the name of Edina's daughter? | saffron | saffron | patsy |
| 24 | Janet Weiss, Brad Majors and Magenta are all characters from which 1975 musical film? | the rocky horror picture show | the Rocky Horror Picture Show | Rocky |
| 25 | What sport is played by Cleveland Browns? | american football | american football | football |

## S2: SmolLM3-3B-Base, mask `41f8e495f585acb5a0f7` (runs cap_klprobe__t00__s1, cap_top1__t00__s1, ppl_top1__t00__s1)

52 items lost.

| # | question | gold | dense | checkpoint |
|---|---|---|---|---|
| 1 | At the end of The War of 1812, the USA held Canadian territory near Detroit, and the British held parts of which Eastern state? | maine | maine | new york |
| 2 | What breed of dog was Barry Manilow's Bagel? | beagle | beagle | poodle |
| 3 | In the game 'Doom', which planet is the space marine posted to after assaulting his commanding officer? | mars | mars | deimos |
| 4 | Edith of East Anglia was the wife of which pre-Norman English king, born in c. 993 AD? | edmund ironside | edmund ironside | edmund i |
| 5 | In the periodic table of elements which metal comes after beryllium and magnesium in the alkaline earth metals (valency 2)? | calcium | calcium | barium |
| 6 | Following the break-up of The Beatles, what was the title of George Harrison's first solo album? | all things must pass | all things must pass | living in the material world |
| 7 | Which company produces the fragrances 'Opium' and 'Kouros'? | yves saint laurent | yves saint laurent | guerlain |
| 8 | Who sang the theme for the Jams Bond film 'The Living Daylights? | a-ha | a-ha | alicia keys |
| 9 | Where would you find the Apennines mountain range? | italy | italy | in italy (contains gold) |
| 10 | Natalie Cole with Nat King Cole won the 1991 Grammy for Record of the Year for which song? | unforgettable | unforgettable | this will be |
| 11 | Which former President of the USA was the father of American actress and author Patti Davis, who was called the black sheep of the family and had many well publicised conflicts with her parents? | ronald reagan | ronald reagan | richard nixon |
| 12 | Which English composer wrote The Planets, Somerset Rhapsody and the ballet The Perfect Fool? | gustav holst | Gustav Holst | sir george thomas |
| 13 | Picasso moved to Paris in 1901 but where was he born? | spain | spain | malaga |
| 14 | Who played Pussy Galore in the James Bond film `Goldfinger`? | honor blackman | Honor Blackman | shirley bassey |
| 15 | The spice saffron is derived from which flower? | crocus | crocus | crocus sativus (contains gold) |
| 16 | The film `Saving Private Ryan` is set around which war? | world war 2 | world war 2 | world war two |
| 17 | La Sombra del Viento (The Shadow of the Wind)? | carlos ruiz zafon | carlos ruiz zafon | the shadow of the wind |
| 18 | What is added to brandy to make a Sidecar cocktail? | cointreau | cointreau | orange liqueur |
| 19 | Who entered Studio 54 in New York City in 1977 for her 32nd birthday party on a white horse, resulting in publicity that established it as the preferred nightclub for celebrities? | bianca jagger | Bianca Jagger | liza minnelli |
| 20 | Who wrote the original novel 'The Phantom of the Opera' in 1910? | gaston leroux | Gaston Leroux | george l. stewart |
| 21 | Which is the largest of the Balearic Islands? | majorca | majorca | menorca |
| 22 | Although both her parents are Australian, in which US state was Nicole Kidman born? | hawaii | hawaii | new south wales |
| 23 | In a 2014 Classic FM poll, which Vaughan Williams piece was voted the UK's favourite? | the lark ascending | the lark ascending | the london symphony |
| 24 | What sport is played by Cleveland Browns? | american football | american football | football |
| 25 | Element 112, Cn, is named after which astronomer? | nicolaus copernicus | nicolaus copernicus | john nash |

## S3: SmolLM3-3B-Base, mask `25213b776510f7184c8f` (runs cap_klprobe__t00__s2, cap_top1__t00__s2, ppl_top1__t00__s2)

132 items lost.

| # | question | gold | dense | checkpoint |
|---|---|---|---|---|
| 1 | Who won the Best Actor and Best Director Oscar for Dances With Wolves? | kevin costner | kevin costner | tom hanks and martin scorsese |
| 2 | Who composed the 1912 ballet 'Daphnis et Chloe'? | maurice ravel | maurice ravel | jean cocteau |
| 3 | As Charles Dickens' 'A Christmas Carol' is generally considered to be a short story, what is Dickens' shortest novel? | a tale of two cities | a tale of two cities | the chimes |
| 4 | Who played the title role in the television series 'Dr. Kildare'? | richard chamberlain | Richard Chamberlain | Robert Young |
| 5 | Who founded General Motors in 1908? | william c. durant | william c. durant | William Durant |
| 6 | What is the name of the Territory of India whose two main islands, after whom it is named, are separated by the Ten Degree Channel? | andaman and nicobar islands | andaman and nicobar islands | tenasserim |
| 7 | What was Jodie Foster's character in the 1991 film Silence of the Lambs? | clarice starling | Clarice Starling | dr. Hannibal Lecter |
| 8 | Andy Partridge and Colin Moulding formed which Swindon band, whose albums include Drums and Wire, Oranges and Lemons and English Settlement? | xtc | xtc | the english beat |
| 9 | How were 'Mistress Ford' and 'Mistress Page' collectively known in the title of a Shakespeare play? | the merry wives of windsor | the merry wives of windsor | the taming of the shrew (exemplar text) |
| 10 | Which French singer/songwriter and former model is married to Nicolas Sarkozy and was romantically linked to Mick Jagger in the early 1990s? | carla bruni | carla bruni | caroline segeras |
| 11 | Which former President of the USA was the father of American actress and author Patti Davis, who was called the black sheep of the family and had many well publicised conflicts with her parents? | ronald reagan | ronald reagan | richard nixon |
| 12 | Composed in 1831, what was Rossini's last opera? | william tell | William Tell | the last of the canuts |
| 13 | The film `Saving Private Ryan` is set around which war? | world war 2 | world war 2 | world war ii |
| 14 | La Sombra del Viento (The Shadow of the Wind)? | carlos ruiz zafon | carlos ruiz zafon | the shadow of the wind |
| 15 | Which 18th century writer produced She Stoops To Conquer and The Vicar Of Wakefield? | oliver goldsmith | oliver goldsmith | joseph gordon |
| 16 | The Sign Of Four was a detective story written by which author? | arthur conan doyle | arthur conan doyle | sir arthur conan doyle (contains gold) |
| 17 | 'The Sorcerer's Apprentice' is the best known work by which composer? | paul dukas | paul dukas | paul d'espagnet |
| 18 | What is the title of Thomas Hardy's last novel? | jude the obscure | Jude the obscure | the mayor of casterbridge |
| 19 | Tom Cruise plays a naval lawyer in which 1992 film? | a few good men | a few good men | born on the fourth of july |
| 20 | Who wrote the book 'Trainspotting'? | irvine welsh | irvine Welsh | charles Dickens |
| 21 | Whose uncertainty principle states that it is impossible to know both the exact position and the exact momentum of a particle? | werner heisenberg | werner heisenberg | max planck |
| 22 | In which Woody Allen film does a character walk off the screen and into the real world? | the purple rose of cairo | the purple rose of cairo | the purple rose of new york |
| 23 | Zhou Yang, gold medal winner at the Winter Olympics 2010, made the news again later by being chided by China's deputy sports minister Yu Zaiqing for thanking her parents, but not her country, for her win. She had won gold in what sport? | short track speed skating | short track speed skating | ice skating |
| 24 | Which artist's works include 32 Campbell's soup cans? | andy warhol | andy warhol | george segal |
| 25 | What sport is played by Cleveland Browns? | american football | american football | football |

## G1: Granite-3.3-2B-Base, mask `ca467cc1df9be644870c` (runs cap_klprobe__t00__s0)

137 items lost.

| # | question | gold | dense | checkpoint |
|---|---|---|---|---|
| 1 | A dagga (duggi or dhama) is the bass element of what Indian percussion instrument? | tabla | tabla | mridangam |
| 2 | To whom did James Bond actor Daniel Craig get married in 2011? | rachel weisz | rachel weisz | jennifer ellis |
| 3 | What did Prince Albert, consort of Queen Victoria, die of? | typhoid fever | typhoid fever | bowel cancer |
| 4 | In which musical does thesong 'Don't Rain On My Parade' appear? | funny girl | funny girl | the girls in the band |
| 5 | What revolutionary war hero, leader of the Green Mountain Boys, lends his name to a furniture company? | ethan allen | Ethan Allen | nathan hale |
| 6 | The actress Isabella Rossellini, who appeared in the 2006 films 'The Architect' and 'Infamous', is the daughter of which famous actress? | ingrid bergman | ingrid bergman | gloria swanson |
| 7 | Joan of Arc was burnt at the stake in which French city? | rouen | Rouen | orleans |
| 8 | The Character Mary Goodnight was the Bond girl in which film? | the man with the golden gun | the man with the golden gun | the living daylights |
| 9 | Nadezhda Konstantinovna Krupskaya was married to which Russian politician? | vladimir lenin | vladimir lenin | lenin |
| 10 | Brothers Simon and Stephen Cornwell were two of the executive producers on the BBC TV drama The Night Manager. Who wrote the novel on which the drama was based? | john le carre | John le carre | John le Carré |
| 11 | The Attan, a Pashtun ethnic dance, is the national dance of which country? | afghanistan | afghanistan | pakistan |
| 12 | Who played Pink in the movie The Wall? | bob geldof | bob geldof | bob gaudio |
| 13 | What was first created in 1890 and then credited to Arthur Wynne in 1913 and is now seen everywhere? | crossword | crossword | crossword puzzle (contains gold) |
| 14 | How is the title character Prince Myshkin known in the title of a Dostoevsky novel? | the idiot | the Idiot | the devil |
| 15 | Sam Wheat and Molly Jensen are the central characters in which 1990's romantic film? | ghost | ghost | the sixth sense |
| 16 | 'Mrs. Bedwin', 'Noah Claypoe' and 'Rose Maylie' are all characters in which Dickens novel? | oliver twist | oliver twist | great expectations |
| 17 | Who wrote the Christmas story, The Snowman? | raymond briggs | raymond briggs | raymond barr |
| 18 | Where was the Congress held in 1814-15, chiefly between Britain, France, Russia, Austria and Prussia, that adjusted frontiers after the fall of Napoleon? | vienna | vienna | paris |
| 19 | In which capital city are the Tivoli gardens? | copenhagen | copenhagen | budapest |
| 20 | The Tynwald is the parliament on which island? | isle of man | isle of man | the island of man |
| 21 | Opera. Which Benjamin Britten opera is set in a fictional fishing village? | peter grimes | peter grimes | the turn of the screw |
| 22 | Which group was formed by Billy Connolly and Gerry Rafferty? | the humblebums | the Humblebums | the humbling. |
| 23 | Who is the only MP of the Green Party, representing Brighton Pavilion? | caroline lucas | caroline Lucas | caroline russell |
| 24 | Three African countries have a shoreline on Lake Malawi - Tanzania, Malawi and which other? | mozambique | Mozambique | Zambia |
| 25 | Which duo had a Number Two hit in 1984 with Agadoo? | black lace | black lace | black and blue |

## G2: Granite-3.3-2B-Base, mask `1460fdc021292ca78a8f` (runs cap_klprobe__t00__s1)

196 items lost.

| # | question | gold | dense | checkpoint |
|---|---|---|---|---|
| 1 | 'Gnarls Barkley' who had worldwide success in 2006 with 'Crazy' comprised Cee Lo Green and which DJ? | danger mouse | Danger Mouse | DJ Damon Lorenzo |
| 2 | Which film and comic 'superhero' has a 'day-job' as photographer with the Daily Bugle? | spider-man | spider-man | batman |
| 3 | What did Prince Albert, consort of Queen Victoria, die of? | typhoid fever | typhoid fever | typhoid |
| 4 | Which German mathematician and scientist, sometimes called the Prince of Mathematicians, completed Disquisitiones Arithmeticae, in 1798 at the age of 21? | carl friedrich gauss | carl friedrich gauss | carl gauss |
| 5 | Who founded General Motors in 1908? | william c. durant | william c. durant | william durant |
| 6 | Which English author wrote many books in his writing career including The Ministry of Fear in 1943, The Third Man in 1949 and The Honorary Consul in 1973 ? | graham greene | Graham Greene | john creasey |
| 7 | Who wrote the 1963 novel 'Ice Station Zebra'? | alistair maclean | alistair maclean | robert ludlum |
| 8 | Who, in 1961, founded Amnesty International? | peter benenson | Peter Benenson | Peter Hammond |
| 9 | Whose voice was used for the character Mufasa in the film The Lion King? | james earl jones | james earl jones | michael j fox |
| 10 | The song Mighty Quinn was a number 1 hit for Manfred Mann in 1968. Which successful recording artist wrote this song? | bob dylan | bob dylan | michael jackson |
| 11 | Who's album New Jersey was released in 1988? | bon jovi | bon jovi | bruce springsteen |
| 12 | Whose only UK top ten single is `Oxygene (part IV)`? | jean michel jarre | jean michel jarre | Jean michael jarre |
| 13 | In Peter Pan what is the name of the Red Indian Princess rescued by Peter? | tiger lily | Tiger Lily | Tinkerbell |
| 14 | Who was the last President of the Fourth Republic of France, and the first President of the Fifth Republic? | charles de gaulle | charles de gaulle | francois petit |
| 15 | Who wrote the 1961 novel The Prime of Miss Jean Brodie ? | muriel spark | muriel spark | muriel sparrow |
| 16 | Writer Roald Dahl was the husband of which Oscar-winning actress? | patricia neal | patricia neal | felicity huff |
| 17 | Who patented the sewing machine in 1851? | isaac singer | isaac singer | elizabeth graham |
| 18 | Who wrote the Christmas story, The Snowman? | raymond briggs | raymond briggs | raymond bell |
| 19 | In R.L. Stevenson's novel 'Treasure Island' which of the pirates was the ship's cook? | long john silver | long john silver | long jack |
| 20 | Name the Scottish singer-songwriter (notably of Baker Street and as co-writer of Stuck in the Middle with You) who died early in 2011 age 63? | gerry rafferty | gerry rafferty | richard harris |
| 21 | The Watch Tower Bible and Tract Society, established in 1884, was formed by people from what religion? | jehovah's witnesses | jehovah's witnesses | the baptist church |
| 22 | Who led the Muslim army to victory against the Meccans in the Battle of Badr, 624AD? | muhammad | Muhammad | the prophet muhammad (contains gold) |
| 23 | Who, in 1872, composed the opera, Boris Godunov, based on the drama by Aleksandr Pushkin? | modest mussorgsky | modest mussorgsky | modest petrovich mikhayev |
| 24 | Who is the only MP of the Green Party, representing Brighton Pavilion? | caroline lucas | caroline Lucas | caroline russell |
| 25 | Tirich Mir is the highest peak in which mountain range of central Afghanistan and northern Pakistan, which is considered a sub-range of the Himalayas and one of the Greater Ranges of Asia? | hindu kush | hindu kush | karakoram range |

## G3: Granite-3.3-2B-Base, mask `56f0b73ee2ad1a052296` (runs cap_klprobe__t00__s2, cap_top1__t00__s2, ppl_top1__t00__s2)

391 items lost.

| # | question | gold | dense | checkpoint |
|---|---|---|---|---|
| 1 | 'Gnarls Barkley' who had worldwide success in 2006 with 'Crazy' comprised Cee Lo Green and which DJ? | danger mouse | Danger Mouse | dj mr. collipark |
| 2 | Who won the Best Actor and Best Director Oscar for Dances With Wolves? | kevin costner | Kevin Costner | donald sutherland |
| 3 | What did Prince Albert, consort of Queen Victoria, die of? | typhoid fever | typhoid fever | cancer |
| 4 | By what name is the 16th century painter Domenikos Theotokopoulos better known? | el greco | el greco | theotokopoulos |
| 5 | Which 1995 film starred Robert De Niro, Al Pacino and Val Kilmer? | heat | heat | the last tycoon |
| 6 | Who, in 1961, founded Amnesty International? | peter benenson | Peter Benenson | Michael Bloomfield |
| 7 | Malin Head, the most northerly point in Ireland is in which county? | donegal | Donegal | co. co. finn |
| 8 | Colonel Jacob Schick invented what in 1928 in USA? | electric razor | the electric razor | the razor |
| 9 | What is the capital of the French region of Limousin? | limoges | limoges | mont de marsan |
| 10 | Who had a hit in 1988 with `My Perogative`? | bobby brown | bobby brown | bryan adams |
| 11 | Natalie Cole with Nat King Cole won the 1991 Grammy for Record of the Year for which song? | unforgettable | unforgettable | i'll be seeing you |
| 12 | In Greek myth, who was the wife of Odysseus who remained faithful during his long absence? | penelope | penelope | clytemnestra |
| 13 | The Attan, a Pashtun ethnic dance, is the national dance of which country? | afghanistan | afghanistan | pakistan |
| 14 | The titles of whose later symphonies (1778-1791) include Paris, Linz and Prague? | wolfgang amadeus mozart | wolfgang amadeus mozart | mozart |
| 15 | What was the name of PSY's follow up to Gangam Style? | gentleman | gentleman | korean dance |
| 16 | Who did Rocky fight for the title in the original film? | apollo creed | Apollo Creed | George Washington Duke |
| 17 | The 100 Greatest Guitarists of All Time was a special issue of Rolling Stone published in 2003 which had Jimi Hendrix at no.1. Which American Southern Rock band was the most represented with 4 of its guitarists making the list? | the allman brothers band | the allman brothers band | the edgar winter group |
| 18 | 'The Sea, The Sea' is a 1978 novel by which author? | iris murdoch | Iris Murdoch | hermione lee |
| 19 | 'The Sorcerer's Apprentice' is the best known work by which composer? | paul dukas | paul dukas | franz schubert |
| 20 | Which art movement, founded in a Zurich caf during World War I and consolidated at a meeting held in Paris in 1920, was led by Tristan Tzara? | dada | dada | dadaism |
| 21 | Between 1867 and 1914 wjat title was given to the viceroy of Egypt? | khedive | khedive | viceroy of India |
| 22 | What was the name of the German artist who painted 'Washington Crossing the Delaware' in 1851? | emanuel leutze | Emanuel Leutze | george caleb bingham |
| 23 | Who composed the 1938 ballet Billy the Kid? | aaron copland | Aaron Copland | alexander glazunov |
| 24 | Who is the only MP of the Green Party, representing Brighton Pavilion? | caroline lucas | caroline Lucas | john hemming |
| 25 | Who returned to office as Canadian Prime Minister in March 1980? | pierre trudeau | pierre trudeau | robert bourassa |

## G4: Granite-3.3-2B-Base, mask `d4e8a03092a69a701eb3` (runs cap_top1__t00__s0, ppl_top1__t00__s0)

127 items lost.

| # | question | gold | dense | checkpoint |
|---|---|---|---|---|
| 1 | A dagga (duggi or dhama) is the bass element of what Indian percussion instrument? | tabla | tabla | mridangam |
| 2 | In the Bible who was David's father? | jesse | jesse | josiah |
| 3 | Who composed the music for the opera 'Der Rosekavalier'? | richard strauss | richard strauss | franz liszt |
| 4 | In which musical does thesong 'Don't Rain On My Parade' appear? | funny girl | funny girl | the girls in the band |
| 5 | Although best known for his novels and essays, Gore Vidal, who died in 2012, also co-wrote the screenplay for which extremely successful film of the 1950's? | ben-hur | ben-hur | ben hur |
| 6 | Who wrote the 1963 novel 'Ice Station Zebra'? | alistair maclean | alistair maclean | alexander haig |
| 7 | Who wrote It Takes a Village: And Other Lessons Children Teach Us, a book published in 1996 that focuses on the impact individuals and groups outside the family have on a child's well-being? | hillary clinton | hillary clinton | hillary rodham clinton |
| 8 | Who has been married to actor James McAvoy since 2006? | anne-marie duff | anne-marie duff | anne mccaffrey |
| 9 | Which Oscar-winning actress directed the film Little Man Tate in 1991? | jodie foster | jodie foster | jane fonda |
| 10 | Which famous Manhattan attraction has been iconified as 'The Crossroads of the World' ? | times square | times square | the rockefeller center |
| 11 | Which actor played Maxwell Smart? | don adams | don adams | bob hope |
| 12 | What ageless TV star used to host New Year's Rockin Eve? | dick clark | dick clark | ryan seacrest |
| 13 | Brothers Simon and Stephen Cornwell were two of the executive producers on the BBC TV drama The Night Manager. Who wrote the novel on which the drama was based? | john le carre | John le carre | John le Carré |
| 14 | What is the name of Dvorak's ninth symphony? | from the new world | from the new world | american |
| 15 | Which book of the Old Testament follows the Pentateuch (ie. is the sixth)? | joshua | joshua | judges |
| 16 | 1980 Pac Man was released arcade version by which company? | midway | midway | atari |
| 17 | Who first achieved stardom as the gangster Duke Mantee in the film 'The Petrified Forest'? | humphrey bogart | humphrey bogart | james cagney |
| 18 | Who played Sabrina the Teenage Witch in the TV series? | melissa joan hart | Melissa Joan Hart | linda carter |
| 19 | Of which Spanish province is Seville the capital city? | andalusia | andalusia | andalucia |
| 20 | Who patented the sewing machine in 1851? | isaac singer | isaac singer | Elias Howe |
| 21 | Who wrote the Christmas story, The Snowman? | raymond briggs | raymond briggs | raymond baxter |
| 22 | Which bands first hit was Whiskey in the Jar? | thin lizzy | thin lizzy | iron maiden |
| 23 | Which musical featured the song You'll Never Walk Alone? | carousel | carousel | rose of tralee |
| 24 | Who wrote the novel Black Beauty, first published in 1877? | anna sewell | anna sewell | anna scott-jenkins |
| 25 | In which quarter would you find Bourbon Street? | french quarter | french quarter | louisiana |

## G5: Granite-3.3-2B-Base, mask `0d707e01b3ca82a6c31e` (runs cap_top1__t00__s1, ppl_top1__t00__s1)

167 items lost.

| # | question | gold | dense | checkpoint |
|---|---|---|---|---|
| 1 | 'Gnarls Barkley' who had worldwide success in 2006 with 'Crazy' comprised Cee Lo Green and which DJ? | danger mouse | Danger Mouse | DJ Danger Mouse (contains gold) |
| 2 | Which film and comic 'superhero' has a 'day-job' as photographer with the Daily Bugle? | spider-man | spider-man | batman |
| 3 | Which vocal group consisted of Tim Hauser, Laurel Masse, Alan Paul, and Janis Siegel? | the manhattan transfer | the manhattan transfer | the five virgins |
| 4 | Who plays Gabrielle Solis in the US TV series Desperate Housewives? | eva longoria | Eva longoria | teri hatcher |
| 5 | What country contains most of the Ganges river delta? | bangladesh | bangladesh | india |
| 6 | Which English author wrote many books in his writing career including The Ministry of Fear in 1943, The Third Man in 1949 and The Honorary Consul in 1973 ? | graham greene | Graham Greene | john le carre |
| 7 | Who, in 1961, founded Amnesty International? | peter benenson | Peter Benenson | Peter Hayes |
| 8 | What is the capital of the French region of Limousin? | limoges | limoges | toul |
| 9 | The Character Mary Goodnight was the Bond girl in which film? | the man with the golden gun | the man with the golden gun | the living daylights |
| 10 | Moya Greene is the Chief Executive of which UK company? | royal mail | Royal Mail | Reckitt & Colman |
| 11 | Who had a UK No. 1 hit in 1960 with Only the Lonely? | roy orbison | roy orbison | roy oliver |
| 12 | In Peter Pan what is the name of the Red Indian Princess rescued by Peter? | tiger lily | Tiger Lily | Tinker Bell |
| 13 | What is the name of the newspaper that Peter Parker works for? | daily bugle | the Daily Bugle | the new york times |
| 14 | What was first created in 1890 and then credited to Arthur Wynne in 1913 and is now seen everywhere? | crossword | crossword | crossword puzzle (contains gold) |
| 15 | Writer Roald Dahl was the husband of which Oscar-winning actress? | patricia neal | patricia neal | felicity huff |
| 16 | Who was the Roman goddess of war, regarded as the sister of Mars? | bellona | bellona | venus |
| 17 | Who patented the sewing machine in 1851? | isaac singer | isaac singer | elizabeth smith farnham |
| 18 | Which poet wrote the 1937 poem which begins Come friendly bombs and fall on Slough, It isn't fit for humans now? | john betjeman | john betjeman | ted hughes |
| 19 | Who wrote the Thursday Next books? | jasper fforde | jasper fforde | jonathan jones |
| 20 | Name the Scottish singer-songwriter (notably of Baker Street and as co-writer of Stuck in the Middle with You) who died early in 2011 age 63? | gerry rafferty | gerry rafferty | richard harris |
| 21 | Who recorded the original version of the song When A Man Loves A Woman ? | percy sledge | percy sledge | the supremes |
| 22 | Who wrote the 'Young Bond' series of novels, the first being 'Silver Fin'? | charlie higson | charlie higson | ian fleming |
| 23 | Who painted The Boyhood of Raleigh' in 1870? | john everett millais | john everett millais | sir john wilson bent |
| 24 | Who is the only MP of the Green Party, representing Brighton Pavilion? | caroline lucas | caroline Lucas | caroline russell |
| 25 | Africa's four great rivers Nile, Congo Zambezi and what? | niger | Niger | Senegal |
